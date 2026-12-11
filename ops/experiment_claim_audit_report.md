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
| NO_CLAIM | 7 |

## experiment_10095_v850_ragtruth_summary_logits_b.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a shard data-collection and readiness receipt (extracting teacher-forced logits for items 170–339 of RAGTruth summaries) that explicitly disclaims any evaluation, training, generation, or scientific efficacy claim. Its operational receipt status would be refuted by failed or missing forward passes, incomplete shard rows, non-zero checkpoint replay divergence (`atomic_resume_max_abs_diff > 0`), non-zero fresh-forward spot-check error (`spot_check_max_abs_logit_error > 0`), or failed milestone gates. It makes no comparative or efficacy claim and lacks evaluation labels, baselines/comparators, and downstream scoring; any downstream consumer reading the `complete_positive` / `positive` tokens as scientific efficacy rather than shard collection readiness would be misreading a receipt.

## WAS THAT CHECKED
Yes for operational receipt integrity; no (by explicit design) for any scientific or comparative claim. Operational checks appear in `current_work_receipt.invocation_counts` (342/342 forwards completed, 0 failed, 1/1 model load completed), `atomic_resume_max_abs_diff` (`0.0`), `spot_check_max_abs_logit_error` (`0.0` across 2 spot-check forwards), `owned_statement_coverage` (`100.0%`), `gate_check_summary` (shown checks passed; 8 of 11 entries elided), and `rows` / `per_unit_rows` (3 of 170 rows shown, 167 elided). Unrelated repository-wide `health_run` (`repository_health`) timed out at 300.07s with `affects_gate: false`. Comparative evaluation against labels or rival baselines is absent by design (`label_access_count: 0`, `evaluator_vault_opened: false`, `generated_tokens: 0`, no training or comparator arms).

## EVIDENCE
- `"methodology": "Authenticated public prompts; C2 memory clear and 1024 padded inputs in 512 token batches. Two teacher-forced passes per answer. Exact fresh forwards, float32 archives and atomic checkpoint replay. No evaluation labels, generation, training or scientific efficacy claim."`
- `"honest_verdict": "complete_positive_v850_ragtruth_summary_logits_b"`
- `"verdict_class": "positive"`
- `"ragtruth_summary_logits_b_ready_score": 1.0`
- `"label_access_count": 0`
- `"evaluator_vault_opened": false`
- `"generated_tokens": 0`
- `"inference_substrate_class": "model_load_no_generation"`
- `"small_ebm_training"` with `"performed": false`
- `"item_count": 170`, `"collection_forwards": 340`, `"spot_check_forwards": 2`, `"total_live_forwards": 342`
- `"forward_calls_completed": 342`, `"forward_calls_failed": 0`
- `"atomic_resume_max_abs_diff": 0.0`
- `"spot_check_max_abs_logit_error": 0.0`
- `"status": "completed"`, `"absolute_metric": 1.0`
- `"affects_gate": false`, `"name": "repository_health"`, `"timed_out": true`

## RECOMMENDATION
KEEP

## experiment_10096_v850_ragtruth_summary_logits_c.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a data-collection and archival receipt for shard `c` (items 340–510) of RAGTruth summary teacher-forced logits, making no comparative or scientific efficacy claim. Its operational readiness and integrity receipt would be refuted by failed or missing forward passes, incomplete item rows, a non-zero `spot_check_max_abs_logit_error`, a non-zero `atomic_resume_max_abs_diff`, or failing owned milestone gates. Any comparative or scientific efficacy claim would require evaluation labels, comparator baselines, and a scored downstream task, all of which this artifact lacks by design.

## WAS THAT CHECKED
Yes for the operational receipt checks: the artifact records completion of all 342 planned live forward passes (340 collection forwards plus 2 spot-check forwards) with zero failures, verifies exact fresh-forward agreement (`spot_check_max_abs_logit_error` of `0.0`) and deterministic checkpoint replay (`atomic_resume_max_abs_diff` of `0.0`), logs 100% owned statement coverage and passing owned gates (`ast_importers`, `owned_pytest`, `coverage_combine`; the separate `health_run` `repository_health` timed out with `affects_gate: false`), and confirms zero label access and no vault opening. No comparative or scientific hypothesis was tested—there are no evaluation labels, comparator arms, generation, or training—and the artifact explicitly disclaims any scientific efficacy claim (though downstream aggregators reading `honest_verdict` or `verdict_class` should treat this strictly as a shard-readiness receipt rather than an efficacy positive).

## EVIDENCE
- `"methodology": "Authenticated public prompts; C2 memory clear and 1024 padded inputs in 512 token batches. Two teacher-forced passes per answer. Exact fresh forwards, float32 archives and atomic checkpoint replay. No evaluation labels, generation, training or scientific efficacy claim."`
- `"honest_verdict": "complete_positive_v850_ragtruth_summary_logits_c"`
- `"verdict_class": "positive"`
- `"ragtruth_summary_logits_c_ready_score": 1.0`
- `"evaluator_vault_opened": false`
- `"label_access_count": 0`
- `"generated_tokens": 0`
- `"inference_substrate_class": "model_load_no_generation"`
- `"small_ebm_training"` -> `"performed": false`
- `"shard_spec"` -> `"start": 340`, `"end": 510`, `"item_count": 170`, `"collection_forwards": 340`, `"spot_check_forwards": 2`, `"planned_forwards": 342`
- `"total_live_forwards": 342`, `"forward_calls_completed": 342`, `"forward_calls_failed": 0`
- `"spot_check_max_abs_logit_error": 0.0`
- `"atomic_resume_max_abs_diff": 0.0`
- `"status": "completed"`, `"absolute_metric": 1.0`
- `"affects_gate": false`, `"timed_out": true`

## RECOMMENDATION
KEEP

## experiment_10097_v850_ragtruth_summary_admission.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a dataset-admission and synthesis receipt artifact making no comparative or scientific efficacy claim; it lacks labels, comparator or baseline arms, detector scoring, configuration perturbations, conformal coverage evaluation, and trained attribution evaluation, so it cannot establish any scientific value claim. For its purely operational admission-readiness receipt, refutation would consist of missing or duplicate items/sources, NaN or Inf values in synthesized frozen-logit diagnostics, nonzero cold-recomputation error on raw `.npy` logit pairs, unverified raw pairs, nonzero label access or an opened evaluator vault, or a failing current-milestone gate.

## WAS THAT CHECKED
Yes for the operational admission checks, and no for scientific/comparative claims (which are explicitly disclaimed as out of scope). In the artifact, admission integrity was checked across all 510 items (`TRAIN180`: 180, `CAL150`: 150, `TEST180`: 180; 0 missing, 0 duplicate item or source IDs, 0 NaN/Inf), vault isolation was checked (0 label accesses, evaluator vault unopened), cold recomputation was checked on all 51 sampled raw `.npy` pairs (0.0 max absolute error), and milestone gates (`ast_importers`, `owned_pytest`, `ruff`, plus 100% owned statement coverage) passed. The separate repo-wide `repository_health` suite timed out (`exit_code: -9`), but `health_run` is explicitly excluded from the gate under `current_milestone_only_v1`. Scientific efficacy, rival baselines, multi-config perturbation (`runtime_configuration_count: 1`), conformal coverage, and trained attribution were not checked because this is a `synthesis_only` receipt with no model inference and no label access.

## EVIDENCE
- `"task_classification": "synthesis_only"`
- `"scientific_efficacy_measured": false`
- `"configuration_perturbation_measured": false`
- `"conformal_coverage_measured": false`
- `"trained_attribution_measured": false`
- `"label_access_count": 0`
- `"evaluator_vault_opened": false`
- `"evaluator_vault_unopened": true`
- `"inference_substrate_class": "no_model_load"`
- `"MODEL_SPECS": []`
- `"generated_tokens": 0`
- `"honest_verdict": "complete_positive_v850_ragtruth_summary_admission"`
- `"verdict_class": "positive"`
- `"ragtruth_summary_admission_ready_score": 1`
- `"admitted_item_count": 510`
- `"unique_source_count": 510`
- `"missing_item_count": 0`
- `"duplicate_item_id_count": 0`
- `"duplicate_source_id_count": 0`
- `"nan_count": 0`
- `"inf_count": 0`
- `"cold_recompute_max_abs_error": 0.0`
- `"max_abs_recompute_diff": 0.0`
- `"raw_pair_count": 51`
- `"verified_raw_pair_count": 51`
- `"gate_policy": "current_milestone_only_v1"`
- `"affects_gate": false`
- `"repository_health"`
- `"timed_out": true`

## RECOMMENDATION
KEEP

## experiment_10098_v850_ragtruth_summary_prospective_energy.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
Because this artifact is a pre-evaluation static prediction-sealing receipt rather than an efficacy or comparative evaluation, it makes no comparative scientific claim to refute. What would refute the receipt's own procedural readiness status (`ragtruth_summary_static_predictions_ready_score: 1`) would be evidence of label leakage (opening the evaluator vault, accessing `TEST180` labels, or accessing `CAL150` labels before freezing parameters) or failing the owned verification/reproducibility gates. Any downstream empirical efficacy claim for `localized_contrastive_energy` would require opening the evaluator vault on `TEST180` (which this artifact lacks by design) and showing non-zero accepted coverage and risk-controlled gains over cheap comparators such as `probability_length_rich` and `cgm_semantic_energy`; notably, on `CAL150`, `localized_contrastive_energy` abstains on all 150 items (`accepted_count: 0`, `accepted_coverage: 0.0`) and essentially ties `probability_length_rich` (`0.0` coverage, AUROC `0.7204` vs `0.7196`). Note that emitting `honest_verdict: "complete_positive_v850_ragtruth_summary_prospective_static"` and `verdict_class: "positive"` on a sealing receipt could be misread by naive downstream aggregation if verdict tokens are counted without checking `scientific_efficacy_measured`.

## WAS THAT CHECKED
Yes for procedural sealing integrity, no for held-out scientific efficacy (by design for this stage). Leakage prevention is logged in `access_audit` (`cal150_accessed: false` at `phase: "parameters_frozen"`), `evaluator_vault_opened: false`, `evaluator_vault_unopened: true`, and `test_label_access_count: 0`, and code/replay checks passed in `gate_check_summary` (`ast_importers`, `owned_pytest`, `ruff`) and `phase_timings_s` (`cold_replay`, `artifact_gates`), while `health_run` timed out on `repository_health` (`affects_gate: false`). Held-out `TEST180` evaluation was not performed here (`scientific_efficacy_measured: false`, `target_certificate_claimed: false`, `heldout_efficacy_evaluated: false` on every row in `rows`), and 25 of the 28 `CAL150` arm rows are elided in the summary artifact.

## EVIDENCE
- `"honest_verdict": "complete_positive_v850_ragtruth_summary_prospective_static"`
- `"verdict_class": "positive"`
- `"ragtruth_summary_static_predictions_ready_score": 1`
- `"scientific_efficacy_measured": false`
- `"target_certificate_claimed": false`
- `"sampling_assumptions_established": false`
- `"secondary_targets_diagnostic_only": true`
- `"evaluator_vault_opened": false`
- `"evaluator_vault_unopened": true`
- `"test_label_access_count": 0`
- `"phase": "parameters_frozen"` and `"cal150_accessed": false`
- `"sealed_test_predictions_reference"` and `"prediction_seal_reference"`
- `"calibration_role": "CAL150"` and `"heldout_efficacy_evaluated": false`
- `"primary_confirmatory_arm": "localized_contrastive_energy"`
- `"arm": "localized_contrastive_energy"`, `"abstained_count": 150`, `"accepted_count": 0`, `"accepted_coverage": 0.0`, `"accepted_risk": null`, `"auroc": 0.7203555555555556`
- `"arm": "probability_length_rich"`, `"abstained_count": 150`, `"accepted_count": 0`, `"accepted_coverage": 0.0`, `"auroc": 0.7196444444444443`

## RECOMMENDATION
KEEP

## experiment_10099_v850_ragtruth_summary_shifted_self_learning.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a prospective prediction-sealing and crash-recovery receipt artifact that explicitly makes no comparative efficacy claim (it records `verdict_class: "null"` and states that `TEST180` efficacy remains unmeasured). Because no comparative claim is made, there is no efficacy claim to refute; what would falsify the operational sealing receipt itself would be any access to held-out `TEST180` labels (`test_label_access_count > 0` or `evaluator_vault_opened: true`), non-reproducible crash recovery (`e2e_020_recovery_max_abs_diff > 0` or `checkpoint_bytes_identical: false`), shadow diagnostics interfering with predictions or updates (`shadow_non_interference_max_abs_diff > 0`), or missing seal digests. Any future comparative efficacy claim for KAN-CL or online spline adaptation over frozen priors and matched online controls would require opening `TEST180` and evaluating sealed predictions on it, which this artifact intentionally does not do.

## WAS THAT CHECKED
Yes for the operational receipt invariants, and no (by design) for comparative `TEST180` efficacy. Within this artifact, vault closure is checked and recorded (`evaluator_vault_opened`, `evaluator_vault_unopened`, `test_label_access_count`, `calibration_label_access_count`), crash-and-resume determinism is checked in `crash_recovery_receipts` and `recovery_evidence` (full, forced crash exit 73, and resume with `max_abs_diff: 0.0` and identical checkpoint bytes), shadow non-interference is checked across all eight entries in `shadow_summaries` (`shadow_non_interference_max_abs_diff: 0.0`), and owned tests/lint/coverage pass in `gate_check_summary` and `owned_statement_coverage` (while the non-gating repository-wide `health_run` timed out). Held-out `TEST180` evaluation was not run; `prior_comparison_summary`, `rows`, and `per_unit_rows` log `STREAM180` online-adaptation metrics only (with 7 of 10 arms, 57 of 60 block rows, and 1797 of 1800 unit rows elided in this view), and none are cited as a comparative win.

## EVIDENCE
- `"honest_verdict": "null_prospective_online_predictions_sealed_test180_unopened"`
- `"verdict_class": "null"`
- `"methodology": "Fit residual heads from released TRAIN180 only. Compare both frozen priors and matched online controls. KAN-CL anchors spline knots using Fisher and activation importance. Prediction seals precede feedback. TEST180 efficacy stays unmeasured."`
- `"ragtruth_summary_online_predictions_ready_score": 1`
- `"evaluator_vault_opened": false`
- `"evaluator_vault_unopened": true`
- `"test_label_access_count": 0`
- `"calibration_label_access_count": 0`
- `"training_label_access_count": 180`
- `"verifier_is_oracle": false`
- `"inference_substrate_class": "no_model_load"`
- `"shadow_limitations": "Paper-inspired proxies only. No formal risk, FDR, or deployment guarantee applies."`
- `"formal_guarantee_claimed": false`
- `"shadow_non_interference_max_abs_diff": 0.0`
- `"checkpoint_bytes_identical": true`
- `"e2e_020_recovery_max_abs_diff": 0.0`
- `"sealed_online_predictions_reference"`

## RECOMMENDATION
KEEP

## experiment_10100_v850_ragtruth_summary_decision_audit.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
On the sealed RAGTruth Summary TEST180 audit, the primary contrastive-energy arm (and the fused/CGM arms) fail to achieve statistically significant positive gains over the probability+length / probability controls under paired bootstrap intervals and Holm-Bonferroni correction, yielding an honest null verdict.

## WHAT WOULD REFUTE IT
The null headline would be refuted if the primary contrast (`localized_contrastive_energy` vs `probability_length_rich`) showed strictly positive 95% paired-bootstrap confidence intervals and Holm-adjusted rejection on AUROC and Brier, or if the null were an artifact of an untestable/degenerate setup (e.g., identical predictions across arms, ceiling-saturated baselines, or a strong unadjusted primary effect suppressed solely by the 104-test Holm correction). Separately, because the frozen selective-acceptance thresholds accepted zero items in both primary arms, the artifact lacks non-empty acceptance sets to test selective accepted-risk reduction under those frozen thresholds (and the excerpt omits 33 elided entries of `paired_bootstrap_contrasts` and truncates the tail of `shifted_self_learning_audit_summary`).

## WAS THAT CHECKED
Yes, in `primary_gap_oracle_distinct_summary`, `combined_rich_fusion_summary`, `secondary_cgm_summary`, `rows`, and `online_arm_metrics`.
1. Could a positive result have occurred? Yes: the corpus is balanced (90 errors out of 180 items), baseline AUROCs sit well below ceiling (~0.61–0.65), and per-unit rows carry distinct continuous probabilities and non-zero per-item AUROC and Brier differences across arms. Neither the primary contrast nor the fused or secondary CGM contrasts reach significance even before Holm adjustment—all 95% CIs straddle zero and unadjusted one-sided p-values range from 0.161 to 0.375—so the null is not an artifact of the 104-test Holm penalty. (On selective acceptance, zero items were accepted in both primary arms, so acceptance risk reduction was untestable under the frozen thresholds and is honestly reported as null with no certificate claimed.)
2. Oracle independence: labels are external sealed RAGTruth hallucination annotations (`verifier_is_oracle = false`), with seal authentication recorded before label opening.
3. Data visibility: seals were authenticated before label opening with no post-opening fits or threshold changes. Although `rows` carry `"source_split": "train"` (reflecting upstream RAGTruth split metadata), any train/test leakage would bias against a null rather than toward one.
4. Rivals: primary and secondary treatments were tested against serious probability+length (`probability_length_rich`) and probability (`cgm_prob_control`) baselines, not dummy arms, and did not beat them.
5. Row validity and truncation: no invalid-row flags appear, severity strata counts reconcile exactly (75 evident + 15 subtle = 90 errors + 90 faithful = 180), and although 33 secondary contrasts and the tail of `shifted_self_learning_audit_summary` are elided/truncated, the preregistered primary gate is present in full and secondary tests cannot rescue a null primary.

## EVIDENCE
- `"honest_verdict": "null"`
- `"primary_gate": "Require positive joint intervals and Holm rejection. Secondary tests cannot rescue primary."`
- `"seals_authenticated_before_label_open": true`, `"authentication_monotonic_timestamp_ns": 2304188062673586`, `"label_open_monotonic_timestamp_ns": 2304188092366486`
- `primary_gap_oracle_distinct_summary`: `"treatment": "localized_contrastive_energy"`, `"control": "probability_length_rich"`, `"result": "null"`; `auroc` has `"point": 0.00925925925925919`, `"lower": -0.0470606422010523`, `"upper": 0.06534206128623693`, `"p_value": 0.3752624737526247`, `"holm_adjusted_p": 1.0`, `"holm_reject": false`; `brier` has `"point": 0.002633265737443602`, `"lower": -0.00856709931609622`, `"upper": 0.013553738484058329`, `"p_value": 0.3170682931706829`, `"holm_adjusted_p": 1.0`, `"holm_reject": false`
- `combined_rich_fusion_summary`: `"result": "null"`, `auroc` `"p_value": 0.21347865213478653`, `brier` `"p_value": 0.20467953204679531`, `"holm_reject": false`
- `secondary_cgm_summary`: `"result": "null"`, `auroc` `"p_value": 0.16148385161483853`, `brier` `"p_value": 0.24067593240675933`, `"holm_reject": false`
- Corpus balance and non-degenerate item scores: `"sample_size": 180`, `"error_count": 90`, `"auroc_contribution_gain": -0.09999999999999999`, `"auroc_contribution_gain": 0.15555555555555556`
- Scoped/unclaimed acceptance and transfer diagnostics: `"control_accepted_count": 0`, `"treatment_accepted_count": 0`, `"target_certificate_claimed": false`, `"domain_runtime_confounded": true`

## RECOMMENDATION
KEEP

## experiment_10101_eighteen_benchmark_regime_synthesis.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This artifact is a pre-execution gate-failure receipt (`blocked_gate_check_v1`) emitted before the experiment ran, so it makes no scientific or comparative claim about the 18-benchmark synthesis named in `title`. Treated strictly as an operational receipt stating that execution was blocked by a failed upstream gate, it would be refuted if all rows in `gates_evaluated` had `passed: true` or if the cited upstream field satisfied `actual == expected`.

## WAS THAT CHECKED
Yes, within `gates_evaluated`: two of the three upstream gates passed (`actual: 1`, `expected: 1`, `passed: true`) and one failed (`exp10092-ragtruth-data2txt-c2-complete-cost`, `c2_complete_cost_ready_score`, `actual: 0`, `expected: 1`, `passed: false`), matching `gate_check_summary`, `status: "blocked"`, and `honest_verdict: "blocked_gate_check_failed"`. No benchmark evaluation, comparator arms, or experimental metrics were run (`duration_s: 0.0`, `blocked_at_layer: "conductor_pre_gate"`).

## EVIDENCE
- `"schema": "blocked_gate_check_v1"`
- `"status": "blocked"`
- `"duration_s": 0.0`
- `"honest_verdict": "blocked_gate_check_failed"`
- `"blocked_at_layer": "conductor_pre_gate"`
- `"gate_check_summary": "1 of 3 gate(s) failed; first failure: exp10092-ragtruth-data2txt-c2-complete-cost.c2_complete_cost_ready_score (actual=0 == expected=1)"`
- `"upstream": "exp10092-ragtruth-data2txt-c2-complete-cost"`
- `"artifact_field": "c2_complete_cost_ready_score"`
- `"expected": 1`
- `"actual": 0`
- `"passed": false`

## RECOMMENDATION
KEEP

## experiment_10102_v850_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is an administrative reconciliation receipt for milestone 2026.12.850, not a scientific or comparative claim, so there is no comparative efficacy or generalization claim to refute; the artifact lacks model evaluations, baseline arms, or newly measured scientific outcomes. Its administrative status (`blocked_v850_upstream_reconciliation`) would only be contradicted if the flagged upstream artifacts (experiments 10092 and 10101) had actually authenticated and cleared without blockers, if its owned checks had failed while reporting readiness, or if downstream consumers treated `paper_ready: true` (the separate FoVer G1-G4 gate snapshot) as a scientific win for v850.

## WAS THAT CHECKED
Yes for administrative reconciliation, no for scientific efficacy (since none is claimed). Upstream producer authentication and blockers are checked and recorded in `authentication_issues`, `identity_issues`, and `gate_check_summary.upstream_blockers` (showing experiment 10092 blocked on GPU timeout/failure and experiment 10101 disqualified with 6 authentication/identity failures). Owned code checks and coverage are recorded in `gate_check_summary.checks` and `owned_statement_coverage`, and the separate G1-G4 publication gate on `experiment_2850_fover_dual_condition_integrity_v4.json` is recorded in `publication_gate_snapshot` (while `health_run` checks `historical_e2e` and `repository_health` timed out with `affects_gate: false`). Note that 11 entries in `outcome_rows`/`per_unit_rows` and 7 entries in `gate_check_summary.checks` are elided in this excerpt, and the artifact lacks any new scientific measurements or comparator arms by design.

## EVIDENCE
- `"honest_verdict": "blocked_v850_upstream_reconciliation"`
- `"claim_scope": "Administrative reconciliation only; no scientific success inferred."`
- `"methodology": "Authenticate all fourteen outcomes. Measure no new science. Owned checks determine readiness. Missing outcomes stay unknown. External blocks stay blocked."`
- `"inference_substrate": "no_model_load_v850_capstone"`
- `"inference_substrate_class": "no_model_load"`
- `"MODEL_SPECS": []`
- `"generated_tokens": 0`
- `"current_measurement": false`
- `"scientific_success_inferred": false`
- `"disposition": "blocked"` and `"execution_blocker": "ValueError:gpu_process_failed_or_timed_out"` (for `"experiment_id": 10092`)
- `"disposition": "disqualified"`, `"producer_authenticated": false`, `"authentication_issue_count": 6`, and `"honest_verdict": "blocked_gate_check_failed"` (for `"experiment_id": 10101`)
- `"upstream_affects_owned_readiness": false` and `"affects_gate": false`
- `"paper_ready": true`, `"unmet_gates": []`, and `"Administrative readiness does not establish scientific efficacy."`

## RECOMMENDATION
KEEP
