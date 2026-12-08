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
| CLAIM_SUPPORTED | 3 |
| NO_CLAIM | 2 |
| CANNOT_DETERMINE | 2 |

## experiment_9985_v842_acl_logits_c.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This artifact is a scaffolding and data-extraction receipt for shard C of `lettucedetect-acl`, not a comparative or scientific performance claim; it lacks labels, comparators, detector training, and evaluation metrics by design. The only falsifiable operational attestations present—that all 280 shard items completed dual-pass teacher-forced logit extraction and archived without corruption—would be refuted by failed or missing forward passes, incomplete item rows, non-zero `spot_check_max_abs_logit_error`, unintended label access (`label_access_count > 0`) or token generation (`generated_tokens > 0`), or failed owned code gates. Any downstream claim that the extracted logit traces detect hallucinations would require label-grounded evaluation against serious baselines, which this artifact does not perform.

## WAS THAT CHECKED
Yes for the operational extraction receipt, and no comparative claim was checked because none is made. Extraction completion and integrity were checked via `current_work_receipts.invocation_counts` (560 attempted, 560 completed, 0 failed), `per_unit_rows`/`rows` (280 items with `status: "completed"`), `label_access_count` (`0`), `generated_tokens` (`0`), `spot_check_max_abs_logit_error` (`0.0` for float32 archive round-trip), `gpu_telemetry`, and `gate_check_summary` (`ast_importers`, `owned_pytest`, `ruff` all passed with 100.0% owned statement coverage; the unrelated full-repo `health_run` timed out with `affects_gate: false`). No label evaluation, comparator arm, or generalization check is present because the artifact only extracts and archives detector inputs (`acl_logits_c_ready_score: 1`) and explicitly defers determinism qualification to Exp9981.

## EVIDENCE
- `task_id`: `"exp9985-acl-logits-c"`, `shard_id`: `"C"`, `shard_item_count`: `280`, `item_count`: `280`
- `honest_verdict`: `"complete_positive_v842_acl_logits_c"`, `verdict_class`: `"positive"`, `acl_logits_c_ready_score`: `1`
- `label_access_count`: `0`, `generated_tokens`: `0`, `inference_substrate_class`: `"model_load_no_generation"`, `verifier_is_oracle`: `false`
- `small_ebm_training` / `performed`: `false`
- `methodology`: `"Exactly two teacher-forced padded passes per item, no generation or evaluator access."`, `"GURI-inspired top-k identity/margin traces are detector inputs, not a trained GURI score."`
- `total_live_forwards`: `560`, `forward_calls_attempted`: `560`, `forward_calls_completed`: `560`, `forward_calls_failed`: `0`
- `spot_check_max_abs_logit_error`: `0.0`, `spot_check_scope`: `"float32 archive round-trip versus in-memory logits; zero extra GPU passes; determinism qualified by Exp9981"`
- `shard_features_reference`, `token_traces_reference`, `raw_npy_manifest_reference`, `raw_npy_pair_count`: `28`
- `per_unit_rows`: `status`: `"completed"`, `absolute_metric`: `1.0`

## RECOMMENDATION
KEEP

## experiment_9986_v842_acl_admission.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a dataset-admission and provenance receipt artifact rather than a scientific or comparative experiment: it performs no model inference, accesses no ground-truth labels, compares no methods or baselines, and reports no efficacy metrics. To the extent its operational verdict (`complete_positive_v842_acl_admission`, `acl_admission_ready_score: 1`) asserts pipeline admission integrity for the 840-item frozen-logit dataset, it would be falsified by a nonzero recomputation discrepancy (`max_abs_recompute_diff > 0`), non-finite feature values (`nan_count > 0` or `inf_count > 0`), item or trace counts failing to match the 840-item split total, label leakage (`label_access_count > 0` or `evaluator_vault_unopened: false`), or a failing milestone gate check.

## WAS THAT CHECKED
Yes, for the admission receipt itself, and no comparative or scientific checks are applicable because none are claimed. Across the pipeline phases (`public_authentication`, `raw_reduction_and_trace_batch_14` through `raw_reduction_and_trace_batch_84`, and `shard_0`–`shard_2_authentication_recompute_features`), the artifact verifies 840 admitted items (`CAL240` 240, `TRAIN300` 300, `TEST300` 300) and 840 token traces, recomputes 84 raw logit pairs with `max_abs_recompute_diff: 0.0`, records `nan_count: 0`, `inf_count: 0`, `label_access_count: 0`, and `evaluator_vault_unopened: true`, and passes its visible milestone code gates (`ast_importers`, `owned_pytest`, `ruff`) with 100.0% statement coverage on owned files. Note that 7 entries in `gate_check_summary` and 84 entries in `rows`/`per_unit_rows` are elided from this view, and the separate full-repository `health_run` (`pytest tests/python -q`) timed out at 600s (`exit_code: -9`), though it is explicitly non-gating (`affects_gate: false`, `gate_policy: "current_milestone_only_v1"`).

## EVIDENCE
- `"task_id": "exp9986-acl-admission"`
- `"task_classification": "synthesis_only"`
- `"scientific_efficacy_measured": false`
- `"inference_substrate_class": "no_model_load"`
- `"MODEL_SPECS": []`
- `"generated_tokens": 0`
- `"role": "pinned_upstream_gguf_provenance"`
- `"inference_invoked": false`
- `"weights_loaded_for_inference": false`
- `"label_access_count": 0`
- `"evaluator_vault_unopened": true`
- `"honest_verdict": "complete_positive_v842_acl_admission"`
- `"verdict_class": "positive"`
- `"acl_admission_ready_score": 1`
- `"admitted_item_count": 840`
- `"token_trace_verified_count": 840`
- `"recomputed_raw_pair_count": 84`
- `"max_abs_recompute_diff": 0.0`
- `"nan_count": 0`
- `"inf_count": 0`
- `"percent_covered": 100.0`
- `"gate_policy": "current_milestone_only_v1"`
- `"affects_gate": false`
- `"timed_out": true`

## RECOMMENDATION
KEEP

## experiment_9987_v842_acl_prospective_energy.json

**CANNOT_DETERMINE**

> Audit-integrity guard: quoted evidence [' with '] does not appear in the artifact, so this verdict was downgraded and must not be acted on.

## VERDICT
CLAIM_OVERSTATED

## THE HEADLINE CLAIM
The experiment emits a `complete_positive` verdict token (`complete_positive_v842_acl_prospective_static`) for a 22-arm ACL prospective static energy study anchored on `primary_arm = localized_contrastive_energy` and `acl_static_predictions_ready_score = 1`.

## WHAT WOULD REFUTE IT
A positive experimental verdict on this study would be refuted by any of the following: (1) failure of `localized_contrastive_energy` to certify non-empty acceptance at the primary Lane B1 target (`alpha = 0.1`, `delta = 0.05`, `n_min = 29`); (2) a cheaper non-energy rival such as `probability_length_rich` (probability + length features without energy) or `combined_rich` certifying equal or more items at the same risk targets on `CAL240` or on a held-out prospective test split; (3) the prospective test split (the 300 unlabelled items beyond `TRAIN300` and `CAL240`) failing to hold risk below `alpha` or failing to beat baselines once unblinded; or (4) gating checks that actually allow empirical non-certification to fail the verdict rather than passing purely on pipeline readiness and mathematically tautological monotonicity. The artifact also lacks any held-out test-set evaluation (only `TRAIN300` and `CAL240` labels were accessed), and the JSON excerpt is truncated mid-`pure_cal240_calibration_summary` (omitting the remaining six arms' calibration details and all top-level keys after `pure_cal240_calibration_summary`, including Lane A, B2, and B3 outputs).

## WAS THAT CHECKED
Partially — and where checked, refutation actually occurred without preventing the `complete_positive` verdict token:
1. Could it have failed? On empirical performance, no. The verdict token is driven by static sealing/readiness (`acl_static_predictions_ready_score = 1`, freeze/leakage checks, and code/replay gates), while every visible arm explicitly disclaims certification (`target_certificate_claimed = false`, `sampling_assumptions_established = false`) and online guarantees (`no online optimization, online coverage or regret guarantee claimed`). The `multialpha_monotonicity_summary` check passes (`passed = true`, `violation_count = 0`) for all 22 arms—including five arms accepting `[0, 0, 0]`—because nested static FST threshold sequences over `alpha = 0.1 < 0.2 < 0.4` are monotone by mathematical construction.
2. Who is the oracle? Mechanical pre-pass confirms `verifier_is_oracle = false`; no circular verifier issue is present.
3. What did the model see? Only `TRAIN300` (300 items) and `CAL240` (240 items) labels were accessed (`label_access_count = 540`, with `cal240_touched_before_pure_cert = false` verified in `access_audit`). Zero prospective test labels were scored (`phase_timings_s` accounts for the full `721.9s` run and ends at sealing and software gates). In `multialpha_monotonicity_summary`, `evaluated_item_count = 840` combines in-sample `TRAIN300`, calibration `CAL240`, and 300 unlabelled items without any held-out risk measurement.
4. What would a real rival do? Checked on `CAL240` in `pure_cal240_calibration_summary` and across all 840 items in `multialpha_monotonicity_summary`, and the primary arm fails/loses: at the primary target `alpha = 0.1`, `localized_contrastive_energy` certifies `0` items (`certified = false`), while `touckan_energy` accepts `155` of 840. At `alpha = 0.2` and `0.4`, the cheaper non-energy baseline `probability_length_rich` beats `localized_contrastive_energy` (`125` vs `88` on `CAL240` and `433` vs `331` of 840 at `0.2`; `178` vs `155` on `CAL240` and `619` vs `536` of 840 at `0.4`), as does `combined_rich` (`125`/`436` at `0.2`; `177`/`614` at `0.4`) and several other arms.
5. Which rows count? No invalid-row filtering bug is visible, though `health_run` (`repository_health`) timed out and failed (`exit_code = -9`, `passed = false`) and was excluded from gating via `affects_gate = false`. Because downstream aggregation reads the `complete_positive` verdict token rather than internal hedges, emitting `complete_positive_v842_acl_prospective_static` for a pre-unblinding sealing receipt whose primary arm fails at `alpha = 0.1` and trails `probability_length_rich` on `CAL240` overstates what the run supports.

## EVIDENCE
- Verdict and readiness token: `"honest_verdict": "complete_positive_v842_acl_prospective_static"`, `"acl_static_predictions_ready_score": 1`, `"primary_arm": "localized_contrastive_energy"`.
- No prospective test labels accessed: `"label_access_count": 540`, `label_access_roles` containing `"TRAIN300"` and `"CAL240"`, `"cal240_touched_before_pure_cert": false`, `"evaluated_item_count": 840`.
- Internal hedges disclaiming empirical guarantees: `"target_certificate_claimed": false`, `"sampling_assumptions_established": false`, `"adaptation": "Static FST acceptance nesting check; no online optimization, online coverage or regret guarantee claimed"`.
- Primary target specification in `methodology`: `Lane B1 primary-first FST-CP alpha=.10 delta=.05 n_min=29`.
- `pure_cal240_calibration_summary` for `localized_contrastive_energy`: at `"0.1"`, `"accepted_count": 0`, `"certified": false`, `"threshold": null`, `"upper_risk": null`; at `"0.2"`, `"accepted_count": 88`, `"certified": true`, `"upper_risk": 0.18512709333168276`; at `"0.4"`, `"accepted_count": 155`, `"certified": true`, `"upper_risk": 0.33592057819608956`.
- `pure_cal240_calibration_summary` for non-energy baseline `probability_length_rich`: at `"0.2"`, `"accepted_count": 125`, `"certified": true`, `"upper_risk": 0.1969897905180593`; at `"0.4"`, `"accepted_count": 178`, `"certified": true`, `"upper_risk": 0.3999110161744527`.
- `pure_cal240_calibration_summary` for `combined_rich`: at `"0.2"`, `"accepted_count": 125`, `"certified": true`, `"upper_risk": 0.16953864304517302`; at `"0.4"`, `"accepted_count": 177`, `"certified": true`, `"upper_risk": 0.39624323522409177`.
- `multialpha_monotonicity_summary`: `localized_contrastive_energy` `accepted_counts` `0`, `331`, `536`; `probability_length_rich` `accepted_counts` `0`, `433`, `619`; `combined_rich` `accepted_counts` `0`, `436`, `614`; `touckan_energy` `accepted_counts` `155`, `379`, `584`; `length_only` `accepted_counts` `0`, `0`, `0` with `"passed": true`, `"violation_count": 0`.
- Non-gating health failure under `health_run`: `"affects_gate": false`, `"name": "repository_health"`, `"exit_code": -9`, `"passed": false`, `"timed_out": true`.

## RECOMMENDATION
NARROW_CLAIM

## experiment_9988_v842_acl_shifted_self_learning.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
In this cached-feature prequential self-learning evaluation on the shifted ACL stream, neither adaptive localized-energy updates nor KAN-CL spline refits outperform the adaptive probability-and-length comparator arms (nor does the summarization warm start outperform the README warm start), yielding a complete null result (`complete_null_v842_acl_shifted_learning`).

## WHAT WOULD REFUTE IT
The null claim would be refuted if any adaptive localized-energy or KAN-CL refit arm achieved a lower prequential Brier score than the corresponding probability-and-length rich comparator (`adaptive_probability_length_rich` or `adaptive_readme_probability_length_rich`), if the summarization warm-start localized-energy arm achieved a lower Brier score than the README warm-start arm, or if the null were an artifact of broken/non-learning updates (e.g., adaptive arms failing to move off their frozen priors), label leakage, or shadow-diagnostic interference. Note that this artifact intentionally does not evaluate on held-out `CAL240` or `TEST300` labels, so out-of-stream test-split performance is outside its scope; also, most individual block rows (77 of 80) and per-unit rows (2397 of 2400) are elided in this view.

## WAS THAT CHECKED
Yes. Across the 10-block delayed-label prequential stream (`block_count: 10`, `block_size: 30`, `label_delay_blocks: 1`, `TRAIN300: 300`, `CAL240: 0`, `TEST300: 0`), `prequential_brier_by_arm` and `warm_start_comparison_summary` directly compare all eight arms—two frozen priors, two localized-energy adaptive arms, two KAN-CL refit arms, and two strong probability-and-length comparators—with predictions sealed prior to block label release (`block_0_predict_seal_save` before `block_0_restricted_label_release`). Refutation was genuinely possible: the adaptive arms did learn substantially from block 0 (`frozen_summ_prior` and `adaptive_localized_energy` both start at `0.5661751228816706` in block 0, while `adaptive_localized_energy` drops to `0.12241823988675882` in block 1 and `0.175870153143937` overall). Despite real headroom, every localized-energy and KAN-CL arm lost decisively to both `adaptive_probability_length_rich` (`0.10573429465598476`) and `adaptive_readme_probability_length_rich` (`0.08390360112641886`), KAN-CL refits underperformed localized energy under both warm starts (and underperformed `frozen_readme_prior` under the README warm start), and `summ_brier` (`0.175870153143937`) underperformed `readme_brier` (`0.12566659518882908`). Execution determinism (`exit73_recovery_summary`), non-interference of all shadow diagnostics (identical before/after learner state hashes), and non-oracle evaluation (`verifier_is_oracle: false`) were all checked and confirmed.

## EVIDENCE
- `"honest_verdict": "complete_null_v842_acl_shifted_learning"`
- `"verdict_class": "null"`
- `"verifier_is_oracle": false`
- `"inference_substrate": "no_model_load_v842_acl_shifted_learning"`
- `"prequential_brier_by_arm"` values: `"frozen_summ_prior": 0.43057845184690924`, `"frozen_readme_prior": 0.1319519092780206`, `"adaptive_localized_energy": 0.175870153143937`, `"adaptive_kan_cl_refit": 0.18168575683120292`, `"adaptive_probability_length_rich": 0.10573429465598476`, `"adaptive_readme_warm_localized_energy": 0.12566659518882908`, `"adaptive_readme_kan_cl_refit": 0.1329668116992407`, `"adaptive_readme_probability_length_rich": 0.08390360112641886`
- `"warm_start_comparison_summary"` values: `"readme_brier": 0.12566659518882908`, `"summ_brier": 0.175870153143937`, `"summ_outperforms_readme_descriptively": false`
- `"label_access_audit"` values: `"CAL240": 0`, `"TEST300": 0`, `"TRAIN300": 300`
- `"stream_schedule"` values: `"block_count": 10`, `"block_size": 30`, `"label_delay_blocks": 1`
- `"preconditions_checked"` values: `"no_model_load": true`, `"no_test_labels": true`, `"roles_validated": true`, `"upstream_authenticated": true`
- `"e2e020_exit73_resume_max_abs_diff": 0.0`
- `"non_interfering": true`, `"affects_predictions": false`, `"affects_updates": false`
- `"learner_state_hash_before": "sha256:bbca98ca10338023ec98b53fe85ced2c9a935992c4514b34242da7b1466172dd"`, `"learner_state_hash_after": "sha256:bbca98ca10338023ec98b53fe85ced2c9a935992c4514b34242da7b1466172dd"`

## RECOMMENDATION
KEEP

## experiment_9989_v842_acl_decision_audit.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
The v842 ACL one-shot TEST300 decision audit completed with a null confirmatory result (`complete_null_v842_acl_decision_audit`, `independent_generalization_score = 0`), establishing no independent generalization gain for the energy treatment over the `probability_length_rich` baseline on joint AUROC and Brier.

## WHAT WOULD REFUTE IT
This null claim would be refuted if `localized_contrastive_energy` (or the adaptive online counterpart) achieved a statistically significant joint AUROC and Brier win (95% bootstrap CI lower bounds above 0 in the `"positive favors treatment"` direction) over the primary control `probability_length_rich` on the 300-item TEST300 cohort, if the scoring pipeline were incapable of detecting a win by construction, or if invalid/undefined rows were silently misread to mask a real treatment advantage. (Note: 18 of 21 entries in both `paired_bootstrap_contrasts` and `online_bootstrap_contrasts`, as well as all `per_unit_rows` after the truncated first item and any top-level summary tables alphabetically after `per_unit_rows`, are absent from this excerpt.)

## WAS THAT CHECKED
Yes, directly in the artifact's primary contrast, subgroup breakdowns, online contrasts, and consistency checks:
- Primary confirmatory contrast (`paired_bootstrap_contrasts[0]`): `localized_contrastive_energy` vs `probability_length_rich` over 10,000 paired bootstrap draws on independent TEST300 contexts is a statistically significant `"loss"` on both AUROC (`-0.0451`, 95% CI `[-0.0754, -0.0166]`) and Brier (`-0.0355`, 95% CI `[-0.0573, -0.0137]`).
- Could it have returned a win? Yes: the secondary contrast (`cgm_secondary_contrast`, `cgm_semantic_energy` vs `cgm_prob_control`) using the exact same paired bootstrap setup returns `"win"` on both AUROC and Brier, confirming the test is not forced to null/loss by construction; meanwhile both `cgm_*` arms lose heavily to the strong rival `probability_length_rich`, so keeping the headline null rather than promoting the weak-comparator win is disciplined.
- Subgroup and split stability: all three `length_tertile_breakdown` strata (`long`: 115, `medium`: 79, `short`: 106; total 300, 150 errors) and both `official_split_diagnostic` partitions (`disjoint`: 221, `official_test`: 79; total 300, 150 errors) show negative point estimates for `localized_contrastive_energy` vs `probability_length_rich` (`"loss"` on `long` and `disjoint`, `"null"` on `medium`, `short`, and `official_test`).
- Online adaptive arms (`online_arm_metrics` and `online_bootstrap_contrasts`): `adaptive_localized_energy` loses significantly to `adaptive_probability_length_rich` on both AUROC and Brier, and all energy/KAN/transfer arms trail the two `probability_length_rich` controls.
- Data hygiene and gating: labels were opened after authentication (`authentication_monotonic_timestamp_ns` < `label_open_monotonic_timestamp_ns`), zero-acceptance operating points are explicitly marked `"undefined_no_accepted_items"` rather than zero, `cold_replay`, `verifier_check`, and `row_lint` all passed, and non-gating `health_run` timeouts are isolated under `affects_gate: false`. The elided 18 contrast entries and truncated remainder of `per_unit_rows` could not be inspected in this excerpt, though the designated primary contrast and full 300-item subgroup/online totals are present.

## EVIDENCE
- `honest_verdict`: `"complete_null_v842_acl_decision_audit"`
- `independent_generalization_score`: `0`; `acl_audit_complete_score`: `1`
- `methodology`: `"One-shot selected-cohort TEST300; confirmatory joint AUROC/Brier primary; auxiliary and subgroup results diagnostic only; no TEST fitting or threshold selection. Grounded long-form synthesis is dialogue/summ/ACL; 3500 items is the overall 12-benchmark N, long-form N=900. Exchangeability and natural prevalence are unestablished."`
- `paired_bootstrap_contrasts` (primary): `treatment`: `"localized_contrastive_energy"`, `control`: `"probability_length_rich"`, `direction`: `"positive favors treatment"`, `sampling_unit`: `"independent TEST300 context"`, `auroc` `point`: `-0.0451111111111111` (`lower`: `-0.07543617510321612`, `upper`: `-0.016626945030885975`, `result`: `"loss"`), `brier` `point`: `-0.03552890241746008` (`lower`: `-0.05732737980878911`, `upper`: `-0.013699673622542813`, `result`: `"loss"`), overall `result`: `"loss"`
- `cgm_secondary_contrast`: `treatment`: `"cgm_semantic_energy"`, `control`: `"cgm_prob_control"`, `auroc` `point`: `0.05742222222222226` (`result`: `"win"`), `brier` `point`: `0.020514546994546468` (`result`: `"win"`), vs `paired_bootstrap_contrasts` where `"cgm_semantic_energy"` against `"probability_length_rich"` has `auroc` `point`: `-0.1764`, `brier` `point`: `-0.10854604977123458`, `result`: `"loss"`
- `online_bootstrap_contrasts`: `treatment`: `"adaptive_localized_energy"`, `control`: `"adaptive_probability_length_rich"`, `auroc` `point`: `-0.03920000000000001`, `brier` `point`: `-0.03208597715728195`, `result`: `"loss"`
- `length_tertile_breakdown` (`long`: `"loss"`, `medium`: `"null"`, `short`: `"null"`) and `official_split_diagnostic` (`disjoint`: `"loss"`, `official_test`: `"null"`, `requested_count_discrepancy`: `true`)
- `authentication_monotonic_timestamp_ns`: `2059789414719907`; `label_open_monotonic_timestamp_ns`: `2059789438622046`
- `final_artifact_checks`: `"cold_replay"` (`passed`: `true`), `"verifier_check"` (`passed`: `true`, `flag_count`: `0`), `"row_lint"` (`passed`: `true`); `accepted_error`: `"undefined_no_accepted_items"`

## RECOMMENDATION
KEEP

## experiment_9990_v842_acl_complete_cost.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
Experiment 9990 (`v842_acl_complete_cost`) is disqualified (`complete_disqualified_v842_acl_complete_cost`), achieving zero on both `cost_inventory_ready_score` and `adaptation_cost_ready_score` while making no positive local speedup or held-out efficacy claim.

## WHAT WOULD REFUTE IT
The disqualification headline would be refuted if the artifact's own gate checks, per-unit rows across all three processes (`uncached/reused/uncached`), and readiness/summary tables showed that all gating checks passed and the criteria for `cost_inventory_ready_score` and `adaptation_cost_ready_score` were actually met (contradicting `complete_disqualified_v842_acl_complete_cost`). Conversely, to verify that disqualification was genuinely earned rather than true-by-construction (for example, guaranteed solely by running teacher-forced passes with zero generation and an unopened evaluator vault), the artifact must expose the explicit disqualification rule/trigger, all entries of `gate_check_summary`, the paired preparation A/B and inference-arm summaries across all 100 items and 3 processes, and the definitions of `cost_inventory_ready_score` and `adaptation_cost_ready_score`.

## WAS THAT CHECKED
No — it cannot be verified from the provided excerpt. Every technical and validity check visible in the excerpt passes (`all_prep_tensors_equal`, `max_cross_process_prob_diff`, `native_decision_parity_rate`, `owned_statement_coverage`, `adaptation_guard_overhead` noninterference/readback/zero TEST300 label access, all 3 visible `gate_check_summary` entries, and 200 completed forward calls with 0 failures in all 3 `current_work_receipts`), while the sole visible failure (`health_run` / `repository_health`, exit code `-15`) explicitly has `affects_gate: false`. Although whole-process `current_work_receipts` durations show the middle process (`run_id: "1"`, the `reused` arm per `methodology`) was not faster than the two `uncached` processes (`346.61s` vs `342.79s` and `346.34s`) and `amdahl_ceiling_summary` shows `frozen_LLM` consumes `2.328s` of `3.365s` per-item service time (capping non-LLM speedup at `1.445x`), the excerpt never states what triggered `complete_disqualified_v842_acl_complete_cost` or set both readiness scores to `0`. The provided JSON lacks: (1) the 8 elided entries in `gate_check_summary`, (2) the full `methodology` string (cut off at 516 chars), (3) all `per_unit_rows` past the mid-object truncation of entry 2 of `process: 0` (missing the remaining items of process 0 and all rows for processes 1 and 2), and (4) every top-level key alphabetically after `per_unit_rows`, where the disqualification reason, readiness rubric, and aggregate cost/arm summaries would appear.

## EVIDENCE
- `honest_verdict`: `"complete_disqualified_v842_acl_complete_cost"`
- `adaptation_cost_ready_score`: `0`
- `cost_inventory_ready_score`: `0`
- `gate_check_summary`: `"name": "ast_importers"`, `"name": "owned_pytest"`, `"name": "coverage_combine"`, `"passed": true`, `"... 8 more entries elided ..."`
- `health_run`: `"affects_gate": false`, `"name": "repository_health"`, `"exit_code": -15`, `"passed": false`
- `all_prep_tensors_equal`: `true`, `max_cross_process_prob_diff`: `0.0`, `native_decision_parity_rate`: `1.0`, `owned_statement_coverage`: `"percent_covered": 100.0`
- `adaptation_guard_overhead`: `"noninterference": true`, `"readback_exact": true`, `"test300_label_access_count": 0`, `"scope": "Released TRAIN300 durable KAN-CL and causal diagnostic guards; no held-out efficacy or paper reproduction claim"`
- `current_work_receipts`: `"current_run_id": "0"` with `"duration_s": 342.791299568`, `"current_run_id": "1"` with `"duration_s": 346.607531642`, `"current_run_id": "2"` with `"duration_s": 346.342572216`, `"forward_calls_completed": 200`, `"generation_calls_completed": 0`, `"inference_substrate_class": "model_load_no_generation"`
- `amdahl_ceiling_summary`: `"component": "frozen_LLM"`, `"component_s": 2.3283227780166666`, `"complete_service_s": 3.3649489034225915`, `"component": "all_non_LLM_with_frozen_LLM"`, `"amdahl_ceiling": 1.4452244058226984`, `"local_speedup_claim": false`
- `evaluator_vault_opened`: `false`, `generated_tokens`: `0`

## RECOMMENDATION
KEEP

## experiment_9991_v842_acl_rust_parity.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
An independent zero-unsafe pure-Rust float64 replay implementation (`contrastive_energy_9991`) achieves numerical and decision parity with the Python reference implementation across 840 ACL items (TRAIN300, CAL240, TEST300), 22 frozen item heads, and 3 token heads, with a descriptive 3.00x single-CPU batch speedup.

## WHAT WOULD REFUTE IT
Any of the following observations in the parity comparison would falsify the claim: (1) `decision_agreement_rate < 1.0` on any item head, split, or token head; (2) floating-point discrepancies (`max_abs_prob_diff`, `max_abs_dscp_pvalue_diff`, or `token_max_abs_diff`) substantially exceeding IEEE-754 float64 rounding tolerance; (3) exact `0.0` differences across all heads and splits or missing Rust execution receipts suggesting Python was compared against itself rather than an independent Rust run; (4) missing/excluded splits, heads, or invalid rows hidden from the aggregate; (5) non-zero `unsafe_block_count` or failing owned parity tests; or (6) parity failures inside the downstream procedures listed in `methodology` (FST-CP, SCRC, SAFER, SCoRE, CiteGuard Span-FDR BH/BY, HG-CRC, frozen CSA certificates, CLIFT, e-Closure, and byte-aligned spans).

## WAS THAT CHECKED
Yes, across all 840 items (`TRAIN300` = 300, `CAL240` = 240, `TEST300` = 300), all 22 item heads, and all 3 token heads in `parity_breakdown`, backed by an actual execution receipt for the compiled Rust binary (`current_work_receipts`) and passing owned tests/coverage (`gate_check_summary`, `owned_statement_coverage`, and `cold_replay`). Non-zero ULP-level differences varying by head and split (`5.55e-17` to `7.77e-16` for probabilities, `7.77e-16` to `1.33e-15` for DS-CP p-values, and `1.11e-16` to `3.33e-16` for token heads) confirm two independent float64 computations were compared, while `decision_agreement_rate` is `1.0` everywhere and no model inference or label access is claimed (`verifier_is_oracle` is `false`, `label_access_count` is `0`, and `descriptive_batch_speedup_x` is explicitly scoped as descriptive-only). One minor limitation: the top-level `parity_breakdown` reports probabilities, DS-CP p-values, token-head diffs, and aggregate `decision_agreement_rate` rather than separate per-procedure numeric breakdowns for FST-CP, SCRC, SAFER, SCoRE, Span-FDR BH/BY, HG-CRC, CSA, CLIFT, e-Closure, or byte-aligned spans (per-unit details live in the referenced `per_unit_rows.json`), and repository-wide `health_run` checks failed/timed out outside the milestone gate (`affects_gate: false`). Neither contradicts the parity claim.

## EVIDENCE
- `honest_verdict`: `"complete_positive_v842_acl_rust_parity"`, `verdict_class`: `"positive"`, `acl_rust_parity_ready_score`: `1`, `verifier_is_oracle`: `false`
- `current_work_receipts` executes `"/home/ianblenke/github.com/ianblenke/carnot/target/release/contrastive_energy_9991"` (`name`: `"rust_evaluation"`, `exit_code`: `0`, `passed`: `true`, `wall_time_s`: `1.6178104800637811`) with `unsafe_block_count`: `0` and `label_access_count`: `0`
- `item_count`: `840`, `head_count`: `22`, `token_head_count`: `3`, `per_unit_rows` `row_count`: `840`, with every item head in `parity_breakdown` reporting `CAL240` (`item_count`: `240`), `TEST300` (`item_count`: `300`), and `TRAIN300` (`item_count`: `300`)
- `decision_agreement_rate`: `1.0` overall and on every listed item head, split, and token head
- Non-zero machine-epsilon diffs confirming independent float64 evaluation: `max_abs_prob_diff_all_heads`: `7.771561172376096e-16` (from `svgp_kan_energy` `TEST300`), `length_only` `max_abs_prob_diff`: `5.551115123125783e-17`, `probability_length_rich` `TRAIN300` `max_abs_dscp_pvalue_diff`: `1.3322676295501878e-15`, and `token_max_abs_diff`: `3.3306690738754696e-16`
- Timing explicitly qualified: `python_batch_ms`: `3207.6480861287564`, `rust_batch_ms`: `1067.794765`, `descriptive_batch_speedup_x`: `3.0039930811318`, `timing_scope`: `"single CPU float64 batch; excludes IO and process startup; descriptive only"`
- Owned gates passed: `owned_pytest` (`passed`: `true`, `exit_code`: `0`), `owned_statement_coverage` `percent_covered`: `100.0`, while `health_run` carries `affects_gate`: `false` under `gate_policy`: `"current_milestone_only_v1"`

## RECOMMENDATION
KEEP

## experiment_9992_v842_capstone.json

**NOT_REVIEWED_BUDGET**
