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
| CLAIM_OVERSTATED | 1 |
| NO_CLAIM | 2 |
| CANNOT_DETERMINE | 1 |

## experiment_9866_v833_prmbench_logits_c.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a data-collection and readiness receipt for PRMBench shard C, not a comparative or scientific evaluation; it lacks evaluator labels, model training, predictive metrics, and comparator baselines by design. The only falsifiable assertions in the receipt are operational shard-readiness properties: that all 200 items completed teacher-forced dual-pass collection (400 collection forwards) without label access or generation, passed milestone gate checks, and reproduced deterministically across the 8 repeated spot-check forwards. Any failed forward call, nonzero `spot_check_max_abs_logit_error`, opened label file, nonzero `generated_tokens`, incomplete item row, or failed milestone gate would refute readiness. (If downstream consumers were to interpret the `complete_positive_v833_prmbench_logits_c` / `positive` verdict tokens as evidence of method performance rather than shard readiness, refutation would require ground-truth labels and a serious comparator baseline, both of which this artifact lacks.)

## WAS THAT CHECKED
Yes for operational collection readiness, and no for scientific or comparative claims (none are made). Operational checks are recorded in `current_work_receipts` (408/408 forwards completed, 0 failed, 0 generation calls), `spot_check_forward_count` / `spot_check_max_abs_logit_error` (0.0 across 8 validation forwards), `preconditions_checked` (`label_files_unopened` true, `exclusive_gpu_lease` true), `label_access_count` (0), `per_unit_rows` (all shown rows `completed`), and `gate_check_summary` (`ast_importers`, `owned_pytest`, `ruff` passed; `health_run` timed out on `repository_health` with `affects_gate` set to false). Comparative effectiveness, DeltaPRM predictive value, and MIG were not checked because the artifact lacks labels, reference-answer probes, and rival baselines.

## EVIDENCE
- `honest_verdict`: `"complete_positive_v833_prmbench_logits_c"`, `verdict_class`: `"positive"`, `prmbench_logits_c_ready_score`: `1`
- `label_access_count`: `0`, `label_files_unopened`: `true`
- `generated_tokens`: `0`, `inference_substrate_class`: `"model_load_no_generation"`
- `small_ebm_training` -> `performed`: `false`
- `item_count`: `200`, `forward_count`: `400`, `spot_check_forward_count`: `8`, `spot_check_max_abs_logit_error`: `0.0`
- `forward_calls_completed`: `408`, `forward_calls_failed`: `0`, `measurement_error`: `null`
- `per_unit_rows` / `rows`: `status`: `"completed"`, `absolute_metric`: `1.0`, `static_role`: `"TEST200"`
- `delta_prm_diagnostics` -> `measured`: `true`, `scope`: `"diagnostic only"`
- `stepwise_marginal_information_gain` -> `measured`: `false`, `reason`: `"No reference answers or reference-answer prefix probes in public dual-pass shard."`
- `shard_features_reference`, `raw_pairs_manifest_reference`, `work_reference`
- `verifier_is_oracle`: `false`

## RECOMMENDATION
KEEP

## experiment_9867_v833_prmbench_admission.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a scaffolding and data-admission receipt artifact making no comparative, evaluative, or generalization claim (no model is loaded, no training is run, no evaluator labels are opened, and no comparator arms or performance metrics exist). As an operational admission receipt only, its admission-readiness status would be refuted by a failed seal/hash authentication, a nonzero float64 recomputation discrepancy (`max_abs_recompute_diff > 0`) on the 60 archived NPY pairs (including the 60 elided rows not printed in full here), missing coverage across the 600 items or 8 categories, nonzero label access (`label_access_count > 0`), or failing owned code/artifact gates. Note also that the artifact lacks any downstream label-scored evaluation or baseline comparison by design, and the full repository pytest suite timed out under a non-gating health check.

## WAS THAT CHECKED
Yes for the operational admission preconditions: the artifact checks and records public seal authentication, raw-pair authentication, exact 600-item coverage across all 8 categories (104 + 65 + 85 + 63 + 89 + 50 + 78 + 66 = 600), zero label access, zero training, float64 recomputation diff of `0.0` across 60 raw pairs (3 rows shown verbatim, 60 elided), and passing owned gate checks (`owned_pytest`, `ruff`, `format`, plus 7 elided checks) with 100% owned statement coverage. No comparative or model-value check was performed because none is claimed; stepwise MIG is explicitly marked unmeasured due to absent reference-answer prefix probes, and the non-gating `repository_health` check timed out at 120s.

## EVIDENCE
- `"task_classification": "synthesis_only"`
- `"task_id": "exp9867-prmbench-admission"`
- `"inference_substrate_class": "no_model_load"`
- `"target_model": "not_applicable_no_model_load"`
- `"operation": "authenticated_archived_tensor_reduction"`
- `"MODEL_SPECS": []`
- `"model_invoked": false`
- `"label_access_count": 0`
- `"evaluator_labels_unopened": true`
- `"training_started": false`
- `"admitted_item_count": 600`
- `"recomputed_raw_pair_count": 60`
- `"max_abs_recompute_diff": 0.0`
- `"prmbench_admission_ready_score": 1`
- `"honest_verdict": "complete_positive_v833_prmbench_admission"`
- `"verdict_class": "positive"`
- `"verifier_is_oracle": false`
- `"measured": false`
- `"scope": "conditional-versus-unconditional step likelihood-gain diagnostic only; not the paper's reference-answer prefix reward"`
- `"affects_gate": false`

## RECOMMENDATION
KEEP

## experiment_9868_v833_prmbench_prospective_energy.json

**CLAIM_OVERSTATED**

## VERDICT
CLAIM_OVERSTATED

## THE HEADLINE CLAIM
Experiment 9868 emits a `complete_positive_v833_prmbench_prospective_static` verdict for fitting, calibrating, and sealing 13 prospective PRMBench energy and transfer heads (with `localized_contrastive_energy` as the primary arm) so that static predictions are ready for downstream evaluation.

## WHAT WOULD REFUTE IT
Any positive empirical claim read from the `complete_positive` verdict token would be refuted if (1) the primary arm `localized_contrastive_energy` fails to beat cheaper non-energy (`probability_length_rich`), combined (`combined_rich`), legacy (`legacy_raw_energy`), or frozen zero-shot transfer (`frozen_fever_combined_transfer`, `frozen_fever_localized_transfer`, `frozen_qa_localized_transfer`) comparators on held-out `TEST200` or unseen `CAL100` data, or (2) the e-closure certification (`pure_cal100_eclosure_summary_2610_35821`) provides no strict action enlargement over standard CRC (`strictly_enlarged_action` remains false) while certifying trivial/weak baselines (`length_only`, `energy_donor`) equally well. As a pure readiness/sealing receipt (`prmbench_static_predictions_ready_score = 1`), the `complete_positive` verdict could not fail on any scientific or comparative outcome because `TEST200` is never opened and CRC/e-closure certification always succeeds by construction (falling back to `safe_endpoint = -1.0` if needed).

## WAS THAT CHECKED
No for prospective generalization, and yes with adverse results on `CAL100`. Held-out `TEST200` evaluation was not run in this artifact (`evaluator_vault_opened` is `false`, `test200_labels_accessed` is `false`, and only `TRAIN300` and `CAL100` labels were accessed, leaving prospective evaluation to a separate downstream run). On `CAL100` (`pure_cal100_eclosure_summary_2610_35821`), all 12 completely visible arms (and the visible target of the 13th, `svgp_kan_energy`, where the artifact JSON is truncated) receive `certified: true` and `strictly_enlarged_action: false` with `threshold` equal to `baseline_threshold`; moreover, `localized_contrastive_energy` does not beat serious baselines on `CAL100` `accepted_count`: at `alpha = 0.1` it gets 45 (tying `combined_rich` at 45 with worse `baseline_crc_corrected_loss` and `kan_tsl_energy` at 45, and only 2 ahead of non-energy `probability_length_rich` at 43); at `alpha = 0.2` it gets 62, losing to `combined_rich` (66), `probability_length_rich` (65), `kan_tsl_energy` (64), and `frozen_fever_combined_transfer` (63); at `alpha = 0.4` it gets 83, losing to `frozen_fever_combined_transfer` (88), `frozen_fever_localized_transfer` (88), `legacy_raw_energy` (87), and `frozen_qa_localized_transfer` (86), and tying `combined_rich` (83, lower loss). Because the artifact is truncated mid-way through `svgp_kan_energy`, any trailing `TRAIN300` OOF summary keys are not visible, but OOF metrics on the training split could not establish prospective generalization when `TEST200` is unopened and `CAL100` already shows no advantage for the primary arm. In addition, the repository-wide `health_run` (`repository_python`) timed out with exit code `-9` and was excluded from gating (`affects_gate: false`).

## EVIDENCE
- `"honest_verdict": "complete_positive_v833_prmbench_prospective_static"`
- `"prmbench_static_predictions_ready_score": 1`
- `"primary_arm": "localized_contrastive_energy"`
- `"operation": "cpu_prmbench_head_fit_oof_calibrate_seal"`
- `"evaluator_vault_opened": false`
- `"test200_labels_accessed": false`
- `"label_access_count": 400`, `"independent_question_count": 600`, `"label_access_roles"`, `"TRAIN300"`, `"CAL100"`
- `"inference_substrate": "no_model_load_v833_prmbench_static"`, `"model_loaded": false`, `"generated_tokens": 0`
- `"safe_endpoint": -1.0`, `"certified": true`, `"strictly_enlarged_action": false`, `"strict_improvement_guaranteed": false`, `"conditional_accepted_risk_certificate": false`
- `"localized_contrastive_energy"` targets: `"0.1"` (`"accepted_count": 45`, `"baseline_crc_corrected_loss": 0.09900990099009901`, `"baseline_threshold": 0.4206617083908001`, `"threshold": 0.4206617083908001`), `"0.2"` (`"accepted_count": 62`, `"baseline_crc_corrected_loss": 0.1782178217821782`, `"baseline_threshold": 0.6691898539584978`, `"threshold": 0.6691898539584978`), `"0.4"` (`"accepted_count": 83`, `"baseline_crc_corrected_loss": 0.3465346534653465`, `"baseline_threshold": 0.9084678235366378`, `"threshold": 0.9084678235366378`)
- `"combined_rich"` targets: `"0.1"` (`"accepted_count": 45`, `"baseline_crc_corrected_loss": 0.0891089108910891`), `"0.2"` (`"accepted_count": 66`), `"0.4"` (`"accepted_count": 83`, `"baseline_crc_corrected_loss": 0.33663366336633666`)
- `"probability_length_rich"` targets: `"0.1"` (`"accepted_count": 43`), `"0.2"` (`"accepted_count": 65`), `"0.4"` (`"accepted_count": 81`, `"baseline_crc_corrected_loss": 0.31683168316831684`)
- `"kan_tsl_energy"` targets: `"0.1"` (`"accepted_count": 45`), `"0.2"` (`"accepted_count": 64`), `"0.4"` (`"accepted_count": 82`)
- `"frozen_fever_combined_transfer"` targets: `"0.2"` (`"accepted_count": 63`), `"0.4"` (`"accepted_count": 88`)
- `"frozen_fever_localized_transfer"` target `"0.4"`: `"accepted_count": 88`
- `"legacy_raw_energy"` target `"0.4"`: `"accepted_count": 87`
- `"frozen_qa_localized_transfer"` target `"0.4"`: `"accepted_count": 86`
- `"length_only"` targets: `"0.1"` (`"accepted_count": 23`, `"certified": true`), `"0.2"` (`"accepted_count": 49`, `"certified": true`), `"0.4"` (`"accepted_count": 71`, `"certified": true`)
- `"energy_donor"` targets: `"0.1"` (`"accepted_count": 14`, `"certified": true`), `"0.2"` (`"accepted_count": 31`, `"certified": true`), `"0.4"` (`"accepted_count": 73`, `"certified": true`)
- `"validity": "Requires finite exchangeability conditional on frozen TRAIN choices; corpus stratification does not prove it"`
- `"health_run"`: `"affects_gate": false`, `"failed"`, `"repository_python"`, `"exit_code": -9`, `"timed_out": true`

## RECOMMENDATION
NARROW_CLAIM

## experiment_9869_v833_prmbench_shifted_self_learning.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
Prequential online shift adaptation from FEVER to PRMBench on `STREAM300` yields an honest null (`complete_null_v833_prmbench_shifted_learning`) scoped strictly to descriptive `STREAM300` adaptation while `TEST200` remains blinded and its online predictions are reproducibly sealed.

## WHAT WOULD REFUTE IT
1. Any blinding violation showing `TEST200` labels were read or scored (e.g., `test200_labels_accessed` true, `test200_label_access_count > 0`, or `TEST200` appearing in `label_access_roles` or `per_unit_rows`).
2. A contradictory positive comparative result on `STREAM300` where the energy/KAN adaptive arms (`adaptive_localized_energy`, `adaptive_kan_tsl_refit`, `legacy_1d_adaptive_kan_tsl`) actually beat the strongest non-energy rival (`adaptive_probability_length_rich`), or an unstated held-out efficacy win contradicting the null verdict.
3. Internal accounting or operational failure: disagreement between block/unit rows and aggregate Brier scores, non-zero crash/resume drift (`crash_recovery_max_abs_diff > 0` or `e2e_020_test_resume_max_abs_diff > 0`), shadow diagnostics mutating learner state (`learner_state_hash_before != learner_state_hash_after` or `non_interfering` false), certificate claims on heuristic shadow tracks (`target_certificate_claimed` true), or unmeasured tracks silently read as zero.

## WAS THAT CHECKED
Yes, across all checks available in the artifact:
- **Blinding and role access**: Checked via `test200_labels_accessed` (`false`), `test200_label_access_count` (`0`), `preconditions_checked.no_test_labels` (`true`), and `label_access_roles` (`["TRAIN300", "CAL100"]`). Held-out `TEST200` efficacy itself is intentionally absent because `TEST200` remains blinded.
- **Comparative null against a serious rival**: Checked in `stream_brier_by_arm` and `comparable_blocks_2_through_15_brier` across 15 blocks (300 items). While all adaptive arms improve over the unadapted `frozen_fever_prior`, the probability-and-length comparator `adaptive_probability_length_rich` (0.12598 overall; 0.11192 blocks 2–15) clearly beats `adaptive_localized_energy` (0.16614 / 0.13583), `adaptive_kan_tsl_refit` (0.20322 / 0.17556), `legacy_1d_adaptive_kan_tsl` (0.22145 / 0.19510), and `adaptive_scale_bias` (0.22230 / 0.19601). The arithmetic linking block 0 Brier (`0.5903567527649556`), blocks 2–15 Brier, and full-stream Brier holds exactly for the arms visible in block 0, though 87 of 90 `rows`, 1,797 of 1,800 `per_unit_rows`, and 72 of 75 `block_acceptance_summary` entries are elided in this artifact view.
- **Reproducibility, non-interference, and honest missingness**: Checked via exit-73 crash-recovery verification (`0.0` max abs diff across full/resume and test predictions), identical pre/post learner state hashes across all shadow suites (`v825_shadows` through `v832_shadows_summary`) with `non_interfering: true`, `target_certificate_claimed: false` on all risk-monitoring tracks, and explicit `measured: false` / `gain: null` on the unmeasured `mig` track. The non-gating full-repository `health_run` timed out (`repository_health`, `affects_gate: false`), which does not alter the experimental null claim.

## EVIDENCE
- `"honest_verdict": "complete_null_v833_prmbench_shifted_learning"`
- `"claim_scope": "descriptive prequential STREAM300 shift adaptation only; TEST200 remains blinded"`
- `"test200_label_access_count": 0`
- `"test200_labels_accessed": false`
- `"no_test_labels": true`
- `"label_access_roles"` containing `"TRAIN300"` and `"CAL100"`
- `"stream_brier_by_arm"`: `"adaptive_probability_length_rich": 0.12598353691426517`, `"adaptive_localized_energy": 0.16613614541993818`, `"adaptive_kan_tsl_refit": 0.20321676357270127`, `"legacy_1d_adaptive_kan_tsl": 0.221453454195302`, `"adaptive_scale_bias": 0.22230014425791148`, `"frozen_fever_prior": 0.37818945808998095`
- `"comparable_blocks_2_through_15_brier"`: `"adaptive_probability_length_rich": 0.11191581565000128`, `"adaptive_localized_energy": 0.13583467346672268`, `"adaptive_kan_tsl_refit": 0.17556390720182596`, `"legacy_1d_adaptive_kan_tsl": 0.19510321858318388`, `"adaptive_scale_bias": 0.1960103865074083`, `"frozen_fever_prior": 0.36303465132748286`
- `"prmbench_online_predictions_ready_score": 1`
- `"crash_recovery_exit_73_verified": true`
- `"crash_recovery_max_abs_diff": 0.0`
- `"e2e_020_test_resume_max_abs_diff": 0.0`
- `"non_interfering": true`, `"affects_predictions": false`, `"affects_updates": false`
- `"learner_state_hash_before": "sha256:0d5faad20a12f0aa6e8311bb5d8447b19a64cd20ed298ac37b42104a9b693d0b"`
- `"learner_state_hash_after": "sha256:0d5faad20a12f0aa6e8311bb5d8447b19a64cd20ed298ac37b42104a9b693d0b"`
- `"methodology": "HONEST_HEURISTIC: descriptive paper-inspired proxies; no paper reproduction or distribution-free coverage guarantee"`
- `"target_certificate_claimed": false`
- `"measured": false` and `"gain": null`

## RECOMMENDATION
KEEP

## experiment_9870_v833_prmbench_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
The v833 PRMBench decision audit reports a complete null result (`complete_null_v833_prmbench_decision_audit`) with an independent generalization score of `0`.

## WHAT WOULD REFUTE IT
This null verdict would be refuted if the gated primary comparison (the 10,000-draw authenticated paired bootstrap or gated decision/certification lanes) actually showed a candidate energy/transfer arm beating the serious baselines (`probability_length_rich`, `combined_rich`, or `adaptive_probability_length_rich`) at the pre-registered decision bar, OR if the null verdict were an artifact of an uncheckable/broken gate, excluded validity-flagged rows, or a wrong-key read silently evaluating to zero.

## WAS THAT CHECKED
No — cannot be verified from the provided artifact excerpt. Every quantitative section visible in the text (`bayesianprm_uncertainty_slice`, `crc_feasibility_2606_29054`, `health_run`, and `lane_a_certification_test200.safer_clopper_pearson_cal100`) is explicitly marked `"affects_gate": false`, and the JSON payload is truncated mid-object inside `lane_a_certification_test200.safer_clopper_pearson_cal100.arms.length_only."0.4"`. As a result, the excerpt lacks: (1) the gated paired-bootstrap results referenced by `authenticated_independent_claim_paired_bootstrap` and `bootstrap_draws: 10000`; (2) the exact primary gate criteria and verdict-derivation logic showing whether a positive outcome was genuinely possible; (3) the truncated comparator arms (`localized_contrastive_energy`, `probability_length_rich`, `svgp_kan_energy`) in `lane_a_certification_test200` and any subsequent lanes (`lane_b` or online gated evaluations); and (4) full-test200 aggregates and row-validity/filtering flags. While the descriptive-only `bayesianprm_uncertainty_slice` shows `adaptive_probability_length_rich` outperforming online energy arms on the `high` slice (AUROC, Brier, and accepted error), it also shows `localized_contrastive_energy` and `adaptive_kan_tsl_refit` ahead on AUROC/Brier in `low` and `localized_contrastive_energy` accepting more items with lower Brier in `high`, so the missing gated paired-bootstrap rows cannot be inferred from the descriptive slices alone.

## EVIDENCE
- `"honest_verdict": "complete_null_v833_prmbench_decision_audit"`
- `"independent_generalization_score": 0`
- `"bootstrap_draws": 10000`
- `"operation": "authenticated_independent_claim_paired_bootstrap"`
- `"authentication_monotonic_timestamp_ns": 1835808957695149` and `"label_open_monotonic_timestamp_ns": 1835808961872094`
- `"bayesianprm_uncertainty_slice"`: `"affects_gate": false`, `"descriptive_only": true`
- `"crc_feasibility_2606_29054"`: `"affects_gate": false`, `"descriptive_only": true`, `"certification_claimed": false`
- `"health_run"`: `"affects_gate": false`
- `"lane_a_certification_test200"` -> `"safer_clopper_pearson_cal100"`: `"affects_gate": false`
- `"bayesianprm_uncertainty_slice"` -> `"high"` -> `"online_arm_metrics"`: `"adaptive_probability_length_rich"` (`"accepted_count": 42`, `"accepted_error": 0.047619047619047616`, `"auroc": 0.8898601398601399`, `"brier": 0.099256120830637`) vs `"adaptive_localized_energy"` (`"accepted_count": 38`, `"accepted_error": 0.05263157894736842`, `"auroc": 0.824009324009324`, `"brier": 0.10420022075449197`) and `"adaptive_kan_tsl_refit"` (`"accepted_count": 42`, `"accepted_error": 0.09523809523809523`, `"auroc": 0.7995337995337995`, `"brier": 0.10910467976084788`)
- `"bayesianprm_uncertainty_slice"` -> `"low"` -> `"static_arm_metrics"`: `"localized_contrastive_energy"` (`"auroc": 0.8834498834498834`, `"brier": 0.11563779557322128`) vs `"probability_length_rich"` (`"auroc": 0.8321678321678322`, `"brier": 0.14728798141888572`)
- `"lane_a_certification_test200"` -> `"safer_clopper_pearson_cal100"` -> `"arms"` -> `"combined_rich"` -> `"0.4"`: `"accepted_count": 83`, `"accepted_error": 0.13253012048192772`, `"calibration_certified": true`, `"risk_violation": false`, `"target_certificate_claimed": false`

## RECOMMENDATION
KEEP

## experiment_9871_v833_prmbench_complete_cost.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
Across three fresh live-GPU processes on 100 sealed PRMBench_Preview TEST200 inputs (600 forwards, 15,600 probability comparisons) and five-arm TRAIN300/CAL100 adaptation, the native Qwen3.8-27B runtime achieves exact probability/decision parity and cross-process determinism with complete, non-interfering service and adaptation cost accounting (explicitly disclaiming TEST efficacy or local external-hardware speedups).

## WHAT WOULD REFUTE IT
Any of the following observations in the artifact's own data would falsify the headline claim:
1. Cross-process GPU nondeterminism (`cross_process_max_abs_diff > 0.0` or `max_cross_process_prob_diff > 0.0`) across the three fresh processes.
2. Probability or CAL-policy decision divergence from the expected Exp9868 reference (`exact_expected_match_rate < 1.0` or `native_decision_parity_rate < 1.0`).
3. Failed or incomplete live forwards (`forward_calls_failed > 0` or `completed_forwards < intended_forwards`), failed durable checkpoint readback (`readback_exact = false`), guard interference with primary scoring/adaptation (`noninterference = false`), or sealed TEST vault leakage (`evaluator_vault_opened = true` or `test200_label_access_count > 0`).
4. Missing or unmeasured cost components (`service_cost_ready_score`, `adaptation_cost_ready_score`, or `cost_inventory_ready_score` equal to `0`), or failure of owned milestone gate checks (`owned_pytest`, coverage, lint).
5. Note on what the artifact lacks (outside its scoped claim): it does not evaluate TEST accuracy/efficacy, does not measure individual per-paper guard runtimes (`individual_paper_cost_s` is `null`), does not show a strict e-Closure action enlargement or non-empty FST-CP certification on CAL100, and elides most per-unit/trace/telemetry entries in this summary view; none of those are claimed in `claim_scope`.

## WAS THAT CHECKED
Yes.
1. Cross-process determinism and parity were checked across three sequential fresh OS processes (`process-0`, `process-1`, `process-2`) on leased GPU1 (`current_work_receipts`, `gpu_telemetry`, `sample_size_budget`), returning `0.0` max diff and `1.0` match/parity across 15,600 probability comparisons and 600 completed live forwards (`0` failed).
2. Service and adaptation costs were empirically measured via disjoint monotonic phase spans (`phase_timings_s`), cold model load timings (`cold_model_load_timings_s`), `warm_uncached` vs `cached_head_only` unit timings (`rows`, `per_unit_rows`), five-arm adaptation and guard clocks (`adaptation_guard_overhead`), and Amdahl ceilings (`amdahl_ceiling_summary`), with `readback_exact: true`, `noninterference: true`, and `0` TEST label accesses.
3. Scoped limitations are honestly surfaced rather than hidden: `pure_CAL_certification.fst_cp` reports `certified: false` (`accepted_count: 0`) across all alpha targets, `eclosure` reports `strictly_enlarged_action: false`, `external_hardware_operation_map` sets `local_speedup_claim: false`, and `health_run` logs unrelated historical FEVER test failures and a repository-wide pytest timeout under `affects_gate: false` (`gate_policy: "current_milestone_only_v1"`), while owned milestone checks (`gate_check_summary`, `owned_statement_coverage`) pass at `100.0%`.
4. The JSON excerpt elides raw per-unit and adaptation trace entries (so full row-by-row recomputation of aggregates from the elided slice alone is not possible here, though `rows`, `phase_timings_s`, `current_work_receipts`, and `amdahl_ceiling_summary` are mutually consistent).

## EVIDENCE
- `honest_verdict`: `"complete_positive_v833_prmbench_complete_cost"`, `verdict_class`: `"positive"`, `verifier_is_oracle`: `false`
- `claim_scope`: `"Native probability parity and measured service cost; no TEST efficacy or local external-hardware acceleration claim."`
- `exact_expected_match_rate`: `1.0`, `native_decision_parity_rate`: `1.0`, `cross_process_max_abs_diff`: `0.0`, `max_cross_process_prob_diff`: `0.0`
- `sample_size_budget`: `completed_forwards`: `600`, `intended_forwards`: `600`, `fresh_processes`: `3`, `independent_questions`: `100`, `probability_comparisons`: `15600`
- `current_work_receipts`: `forward_calls_completed`: `200`, `forward_calls_failed`: `0`, `model_loads_completed`: `1`, `model_invoked`: `true` (for each of `process-0`, `process-1`, `process-2`)
- `service_cost_ready_score`: `1`, `adaptation_cost_ready_score`: `1`, `cost_inventory_ready_score`: `1`
- `evaluator_vault_opened`: `false`, `test200_label_access_count`: `0`, `test_label_access_count`: `0`
- `adaptation_guard_overhead`: `complete_clock_s`: `4.416750149`, `durable_five_arm_learning`: `4.339632527`, `guard_bundle`: `0.07033131`, `readback_exact`: `true`, `noninterference`: `true`, `updates`: `75`, `completed_blocks`: `15`
- `rows`: `boundary`: `"warm_uncached"`, `mean_wall_time_s`: `1.3719742824649293`, `n`: `300`; `boundary`: `"cached_head_only"`, `mean_wall_time_s`: `0.0006204998404202064`, `n`: `300`
- `amdahl_ceiling_summary`: `component`: `"frozen_LLM"`, `measured_fraction`: `0.8739227605290887`, `local_speedup_claim`: `false`; `component`: `"statistics_and_heads"`, `measured_fraction`: `0.0828449715416383`, `local_speedup_claim`: `false`; `component`: `"guards"`, `measured_fraction`: `0.00010333915764947353`, `local_speedup_claim`: `false`
- `gate_check_summary`: `name`: `"owned_pytest"`, `passed`: `true`; `owned_statement_coverage`: `percent_covered`: `100.0`
- `health_run`: `affects_gate`: `false`, `failed`: `"historical_fever_e2e"`, `"repository_health"`

## RECOMMENDATION
KEEP

## experiment_9872_v833_prmbench_rust_parity.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
The compiled Rust binary (`contrastive_energy_9872`) achieves float64 probability and selective-decision parity with the Python reference implementation and sealed upstream experiment 9868 predictions across all 26 frozen heads, 600 items, and 6 selective rules without loading a model or opening TEST200 labels.

## WHAT WOULD REFUTE IT
Parity would be refuted by any non-trivial probability discrepancy above float64 rounding precision between the Rust binary and either the live Python implementation or the sealed experiment 9868 predictions (on any of the 26 heads or 3 splits), any decision agreement rate below `1.0` on primary or selective rules, a Rust execution or JSON round-trip failure, or a failure in the owned Rust/Python test gates. Additionally, because the artifact notes that null threshold certificates accept nothing and does not report per-rule accept vs. reject counts, showing that selective-rule agreement was vacuously achieved on all-reject decisions (without testing non-trivial threshold boundaries) would weaken the selective-decision portion of the parity claim (though not the continuous float64 probability or primary-decision parity).

## WAS THAT CHECKED
Yes, across `current_work_receipts`, `parity_breakdown`, `gate_check_summary`, and top-level parity/gate fields. The Rust binary (`contrastive_energy_9872`) was invoked independently on only `fitted_heads.json` and `static_views.json` (never receiving the Python or sealed prediction files) to produce `rust_predictions.json`. All 26 heads (13 per lane across Lanes A and B) and all 600 items (`TRAIN300`: 300, `CAL100`: 100, `TEST200`: 200) were checked against both live Python scoring (max diff `8.881784197001252e-16` on `svgp_kan_energy` and `pure_cal100::svgp_kan_energy`) and sealed experiment 9868 predictions (non-zero ULP-level diffs from `5.551115123125783e-17` to `9.992007221626409e-16` across all 26 heads, confirming genuine independent float64 computation rather than tautological copying). All primary and selective rules (23,400 decisions per rule across 6 rules) achieved `1.0` agreement, with `verifier_is_oracle` false, `label_access_count` at 0, and acceleration explicitly disclaimed as descriptive only. Two minor gaps the artifact lacks: it does not report accept/reject counts for the selective rules (so non-trivial acceptance volume cannot be verified from this summary alone), and historical repo-wide health checks (`historical_workspace_fmt`, `historical_library_clippy`, and `repository_health` timeout) failed outside the `current_milestone_only_v1` gate while all owned tests, clippy, lint, format, and 100% statement coverage gates passed.

## EVIDENCE
- `"honest_verdict": "complete_positive_v833_prmbench_rust_parity"`
- `"verdict_class": "positive"`
- `"prmbench_rust_parity_ready_score": 1`
- `"verifier_is_oracle": false`
- `"label_access_count": 0`
- `"TEST200_labels_unopened"`
- `"operation": "f64_head_scoring_parity"`
- `"/home/ianblenke/github.com/ianblenke/carnot/target/release/contrastive_energy_9872"`
- `"/home/ianblenke/github.com/ianblenke/carnot/results/raw/experiment_9868_v833_prmbench_prospective_energy/1796533867551071079/fitted_heads.json"`
- `"/home/ianblenke/github.com/ianblenke/carnot/results/raw/experiment_9867_v833_prmbench_admission/1796532583666078319/static_views.json"`
- `"/home/ianblenke/github.com/ianblenke/carnot/results/raw/experiment_9872_v833_prmbench_rust_parity/1796539057995027404/rust_predictions.json"`
- `"name": "rust_evaluation"`, `"exit_code": 0`, `"passed": true`
- `"item_count": 600`, `"heads": 26`, `"decision_count": 23400`
- `"decision_agreement_rate": 1.0`, `"agreement_rate": 1.0`
- `"max_abs_prob_diff_all_heads": 8.881784197001252e-16`
- `"svgp_kan_energy"`, `"max_abs_prob_diff": 8.881784197001252e-16`, `"sealed_max_abs_prob_diff": 9.992007221626409e-16`
- `"sealed_test200"`, `"max_abs_prob_diff": 9.992007221626409e-16`
- `"rust_json_float_roundtrip": true`, `"rust_unsafe_blocks_count": 0`, `"cargo_test_passed": true`, `"cargo_clippy_passed": true`, `"percent_covered": 100.0`
- `"timing_scope": "single scoring batch; excludes JSON IO and process startup; descriptive only"`
- `"No label decoding, training, inference, efficacy or acceleration claim."`
- `"gate_policy": "current_milestone_only_v1"`, `"affects_gate": false`

## RECOMMENDATION
KEEP

## experiment_9873_v833_capstone.json

**NOT_REVIEWED_BUDGET**
