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
| NO_CLAIM | 8 |

## experiment_10146_v854_musr_admission.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a scaffolding and numerical-custody receipt artifact for MuSR feature admission, not a comparative or scientific efficacy claim (`scientific_efficacy_measured` is `false`, `label_access_count` is `0`, and no model inference, labels, baselines, or evaluation metrics are present). For the operational admission receipt itself, refutation would be: any label or evaluator-vault access (`label_access_count > 0` or `evaluator_vault_opened == true`), any numerical recomputation mismatch (`raw_pair_max_abs_error > 0`), any split/item count inconsistency or unadmitted row (`status != "admitted"`), or a failing milestone gate (`passed == false`). Note that the artifact lacks any efficacy score, comparator arm, or label-grounded test, so downstream consumers reading `verdict_class` or `honest_verdict` must not interpret this custody receipt as a scientific result.

## WAS THAT CHECKED
No for scientific or comparative refutation, because no comparative claim is made (no baselines, no labels, no calibration/adaptation/attribution, and no model inference). Yes for the operational admission receipt checks, within what is visible in the artifact: vault custody (`evaluator_vault_opened`, `evaluator_vault_unopened`, `label_access_count`), numerical recomputation on 30 pairs (`raw_pair_recompute_count`, `raw_pair_max_abs_error`), split totals matching `admitted_item_count` and all five feature summaries (`item_count: 300`), owned coverage (`owned_statement_coverage`), and 3 visible `gate_check_summary` checks (`ast_importers`, `owned_pytest`, `ruff`) all pass. This view elides 7 of 10 `gate_check_summary` entries and 297 of 300 rows in `rows` and `per_unit_rows` (so the remaining gates and rows cannot be directly inspected here), and the non-gating `health_run` (`repository_health`) timed out at 120s (`affects_gate: false`).

## EVIDENCE
- `honest_verdict`: `complete_positive_v854_musr_admission`
- `verdict_class`: `positive`
- `scientific_efficacy_measured`: `false`
- `methodology`: `Admission certifies public numerical custody only.`
- `label_access_count`: `0`
- `evaluator_vault_opened`: `false`, `evaluator_vault_unopened`: `true`
- `inference_substrate_class`: `no_model_load`, `generated_tokens`: `0`, `inference_invoked`: `false`, `weights_loaded_for_inference`: `false`
- `admitted_item_count`: `300`, `musr_admission_ready_score`: `1`, `status`: `admitted`
- `raw_pair_recompute_count`: `30`, `raw_pair_max_abs_error`: `0.0`
- `percent_covered`: `100.0`, `gate_policy`: `current_milestone_only_v1`
- `health_run` (`repository_health`): `affects_gate`: `false`, `timed_out`: `true`, `passed`: `false`

## RECOMMENDATION
KEEP

## experiment_10147_v854_musr_prospective_energy.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This artifact is a prospective static sealing and calibration receipt that explicitly makes no comparative efficacy claim or target risk-certificate claim. Because no scientific claim is asserted, there is no comparative headline to falsify; the receipt's own disqualified/non-ready status would be contradicted only if the artifact simultaneously claimed held-out efficacy or a valid certificate despite an unopened evaluator vault and zero accepted coverage, or if the access audit showed held-out or calibration label leakage before parameter freezing. To make a testable comparative claim in a downstream run, the unopened evaluator vault would have to be evaluated against serious baselines (e.g., frozen base-model probability/margin thresholds) with non-zero accepted coverage and controlled risk; the artifact currently lacks any held-out test evaluation, non-null GeoCA/SHIFT-JEV acceptance thresholds, full unelided arm rows (28 of 31 `rows` are elided), and the truncated tail after `shift_jev_calibration_summary`.

## WAS THAT CHECKED
No held-out efficacy comparison was checked, by design: the evaluator vault remains unopened (`evaluator_vault_opened` is `false`, `evaluator_vault_unopened` is `true`), `scientific_efficacy_measured` and `test_efficacy_measured` are `false`, and all shown `rows` carry `heldout_efficacy_evaluated: false` on `Pure-CAL90`. What WAS checked in the receipt is consistent with its disqualified static status: `access_audit` logs `TRAIN120` (120 items), `parameters_frozen` with `cal90_accessed: false`, and `CAL90` (90 items) totaling `label_access_count: 210`; on `Pure-CAL90`, all shown arms abstain on all 90 items (`accepted_count: 0`, `accepted_coverage: 0.0`, `accepted_risk: null`), all 31 GeoCA entries and all shown SHIFT-JEV entries have `threshold: null`, and all 31 CPR entries have `cutoff: null` on `murder_mystery` (`support: 6`, `quantile_rank: 7`), matching `musr_static_predictions_ready_score: 0` and `honest_verdict: "complete_disqualified_v854_musr_prospective_static"`. The artifact lacks held-out test scores, live model inference (`generated_tokens: 0`, `no_model_load`), and a passing `health_run` (`repository_health` timed out at 120s, marked `affects_gate: false`), none of which contradict a non-claim receipt.

## EVIDENCE
- `"honest_verdict": "complete_disqualified_v854_musr_prospective_static"`
- `"scientific_efficacy_measured": false`
- `"evaluator_vault_opened": false`
- `"evaluator_vault_unopened": true`
- `"musr_static_predictions_ready_score": 0`
- `"test_efficacy_measured": false`
- `"target_certificate_claimed": false`
- `"sampling_assumptions_established": false`
- `"heldout_efficacy_evaluated": false`
- `"calibration_role": "Pure-CAL90"`
- `"abstained_count": 90`
- `"accepted_count": 0`
- `"accepted_coverage": 0.0`
- `"accepted_risk": null`
- `"threshold": null`
- `"cal90_accessed": false`
- `"label_access_count": 210`
- `"inference_substrate": "cpu_fitted_selectors_on_authenticated_frozen_logits"`
- `"inference_substrate_class": "no_model_load"`
- `"generated_tokens": 0`
- `"sealed_predictions_reference"`

## RECOMMENDATION
KEEP

## experiment_10148_v854_musr_shifted_self_learning.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a prospective prediction-sealing and operational-readiness receipt, not a comparative efficacy claim (`TEST90` remains unopened and unmeasured). What would falsify its receipt/readiness status would be: (1) evidence that the held-out `TEST90` evaluator vault was opened or calibration labels were read (`evaluator_vault_opened` true or `calibration_label_access_count` > 0); (2) non-zero drift between full, crash-resumed, and shadowed executions (`max_abs_diff` > 0 or `checkpoint_bytes_identical` false); (3) block-0 adapted arms differing from their frozen priors before target feedback is released; or (4) any comparative efficacy claim being asserted on `STREAM120` or `TEST90` (especially since `frozen_from_mmlu` beats all adapted arms on `STREAM120`). Because `TEST90` is unopened, the artifact lacks any held-out efficacy evaluation of shifted self-learning.

## WAS THAT CHECKED
Yes for the operational sealing and readiness receipts; no comparative efficacy test on `TEST90` was run (by design). Vault isolation is logged via `evaluator_vault_opened`, `evaluator_vault_unopened`, and `calibration_label_access_count`. Deterministic crash recovery and shadow non-interference are checked in `crash_recovery_receipts` and `recovery_evidence` (`full` run with `--shadows`, forced `crash` exiting `73`, and `resume` exiting `0` yielding `0.0` max absolute difference and identical checkpoint bytes). Block-0 online causality is consistent in `rows` (identical block-0 Brier and logloss for `frozen_from_mmlu` and `spline_refit_from_mmlu`) and in shadow traces (`fit_blocks` strictly preceding each `block`). Cheap baselines (`frozen_from_mmlu`, `frozen_from_ragtruth_summary`, `probability_from_mmlu`, `probability_from_ragtruth_summary`) are included in `prior_comparison_summary`, where `frozen_from_mmlu` has the lowest `STREAM120` Brier and logloss, consistent with emitting a `null_*` sealing receipt rather than a positive claim. Separately, `health_run` records that `repository_health` timed out (`exit_code` `-9`, `affects_gate` `false`), while `owned_pytest` passed under `current_milestone_only_v1`. Held-out `TEST90` performance remains unchecked until the vault is opened.

## EVIDENCE
- `honest_verdict`: `"null_prospective_online_predictions_sealed_test90_unopened"`
- `methodology`: `"Fit spline residuals on released TRAIN120 only. Compare both localized energy priors and matched probability controls. KAN-CL anchors spline knots with Fisher and activation importance. Prediction seals precede feedback. TEST90 efficacy stays unmeasured."`
- `musr_online_predictions_ready_score`: `1`
- `evaluator_vault_opened`: `false`, `evaluator_vault_unopened`: `true`, `calibration_label_access_count`: `0`
- `online_heads_reference`, `online_predictions_reference`, `online_seal_reference`
- `recovery_evidence`: `checkpoint_bytes_identical`: `true`, `max_abs_diff`: `0.0`, `passed`: `true`, `shadow_non_interference_max_abs_diff`: `0.0`, `e2e_020_recovery_exit_code`: `73`, `e2e_020_recovery_max_abs_diff`: `0.0`
- `shadow_limitations`: `"Paper-inspired proxies only. No formal risk, FDR, or deployment guarantee applies."`; `affects_predictions`: `false`, `affects_updates`: `false`, `formal_guarantee_claimed`: `false`, `non_interfering`: `true`
- `regime_comparison` `limitations`: `"Source support differs: MMLU360 versus Summary180. Domain and task differences remain coupled. Stream order has no timestamps."`
- `prior_comparison_summary` (`n`: `120`): `"frozen_from_mmlu"` (`brier`: `0.24496654961121567`, `logloss`: `0.6830732270835989`) vs `"spline_refit_from_mmlu"` (`brier`: `0.406448043987783`, `logloss`: `1.4164021888376963`), `"kan_cl_from_mmlu"` (`brier`: `0.40988253055856966`, `logloss`: `1.440325698510421`), `"probability_from_ragtruth_summary"` (`brier`: `0.3076219731932187`, `logloss`: `1.023302442830737`), `"spline_refit_from_ragtruth_summary"` (`brier`: `0.3540832342574952`, `logloss`: `1.4159105697533896`), `"kan_cl_from_ragtruth_summary"` (`brier`: `0.35583110800973966`, `logloss`: `1.4212201606395878`)
- `rows` block `0`: `"frozen_from_mmlu"` and `"spline_refit_from_mmlu"` both report `brier`: `0.23146574353791097`, `logloss`: `0.6560075034192442`, `n`: `30`
- `gate_policy`: `"current_milestone_only_v1"`, `"owned_pytest"` `passed`: `true`; `health_run`: `affects_gate`: `false`, `"repository_health"`, `exit_code`: `-9`, `timed_out`: `true`

## RECOMMENDATION
KEEP

## experiment_10149_musr_decision_audit.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a pre-execution gate-failure receipt that makes no empirical or comparative claim; the only observation in its own data that would contradict its blocked-receipt status is if all entries in `gates_evaluated` had `passed` equal to `true` (or `actual` matching `expected`), or if the artifact claimed experimental outcomes or a positive verdict despite reporting zero runtime and a pre-gate block.

## WAS THAT CHECKED
Yes, directly in `gates_evaluated`, `blocked_diagnostic_contract`, and the top-level failure fields: 2 of the 3 upstream gates passed and 1 (`exp10147-musr-prospective-energy`, field `musr_static_predictions_ready_score`) failed with `actual` 0 against `expected` 1, matching `gate_check_summary` and `honest_verdict`. The artifact lacks any experimental rows, sealed-vault evaluations, or comparative metrics because execution never started.

## EVIDENCE
- `"schema": "blocked_gate_check_v1"`
- `"status": "blocked"`
- `"duration_s": 0.0`
- `"honest_verdict": "blocked_gate_check_failed"`
- `"blocked_at_layer": "conductor_pre_gate"`
- `"gate_check_summary": "gate-unsat(final): 1 of 3 gate(s) failed; first failure: exp10147-musr-prospective-energy.musr_static_predictions_ready_score (actual=0 == expected=1)"`
- `"gates_evaluated"`
- `"upstream": "exp10146-musr-admission"`, `"passed": true`
- `"upstream": "exp10147-musr-prospective-energy"`, `"artifact_field": "musr_static_predictions_ready_score"`, `"expected": 1`, `"actual": 0`, `"passed": false`
- `"upstream": "exp10148-musr-shifted-self-learning"`, `"passed": true`

## RECOMMENDATION
KEEP

## experiment_10150_musr_c2_complete_cost.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This artifact is a pre-execution gate-check receipt rather than an experimental result, so it makes no comparative or empirical claim. The operational receipt itself would only be refuted by its own data if all four evaluated upstream gates had passed while still reporting a blocked verdict, or if the reported failure fields contradicted the `gates_evaluated` records.

## WAS THAT CHECKED
Yes, for internal consistency of the receipt. All four prerequisite checks are enumerated in `gates_evaluated`: three pass (`actual` 1, `expected` 1, `passed` true) and one fails (`exp10147-musr-prospective-energy` on `musr_static_predictions_ready_score` with `actual` 0 vs `expected` 1, `passed` false), matching the top-level failure fields, `blocked_diagnostic_contract`, and `gate_check_summary`. Because execution halted at `conductor_pre_gate` with `duration_s` 0.0, no experiment, measurements, baselines, or comparative claims were produced.

## EVIDENCE
- `"schema": "blocked_gate_check_v1"`
- `"status": "blocked"`
- `"duration_s": 0.0`
- `"honest_verdict": "blocked_gate_check_failed"`
- `"blocked_at_layer": "conductor_pre_gate"`
- `"gate_check_summary": "gate-unsat(final): 1 of 4 gate(s) failed; first failure: exp10147-musr-prospective-energy.musr_static_predictions_ready_score (actual=0 == expected=1)"`
- `"failed_upstream": "exp10147-musr-prospective-energy"`
- `"failed_field": "musr_static_predictions_ready_score"`
- `"expected": 1`
- `"actual": 0`
- `"passed": false`

## RECOMMENDATION
KEEP

## experiment_10151_musr_rust_parity.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
There is no experimental or comparative claim to refute: the experiment described in `title` never ran. The receipt's only factual record—that execution was blocked at the pre-gate layer because an upstream prerequisite gate failed—would be refuted if `gates_evaluated` showed all gates passing (`passed: true`), if `failed_observed` equaled `failed_expected`, or if the artifact emitted a positive experimental verdict despite being blocked with zero execution time.

## WAS THAT CHECKED
Yes, at the pre-gate receipt level: `gates_evaluated` explicitly records both upstream prerequisite checks with their expected values, observed values, operators, pass flags, artifact paths, and SHA-256 digests, and matches `blocked_diagnostic_contract`, `gate_check_summary`, and `honest_verdict`. No parity, benchmark, or comparative checks from `title` were run because the artifact lacks any experimental execution after being halted at `conductor_pre_gate`.

## EVIDENCE
- `schema`: `blocked_gate_check_v1`
- `status`: `blocked`
- `honest_verdict`: `blocked_gate_check_failed`
- `blocked_at_layer`: `conductor_pre_gate`
- `duration_s`: `0.0`
- `gate_check_summary`: `gate-unsat(final): 1 of 2 gate(s) failed; first failure: exp10147-musr-prospective-energy.musr_static_predictions_ready_score (actual=0 == expected=1)`
- `gates_evaluated` entry 1: `upstream`: `exp10146-musr-admission`, `artifact_field`: `musr_admission_ready_score`, `expected`: `1`, `actual`: `1`, `passed`: `true`
- `gates_evaluated` entry 2: `upstream`: `exp10147-musr-prospective-energy`, `artifact_field`: `musr_static_predictions_ready_score`, `expected`: `1`, `actual`: `0`, `passed`: `false`

## RECOMMENDATION
KEEP

## experiment_10153_v854_summ_long_cohort_authority.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a cohort-sealing and readiness scaffolding receipt, not an empirical or comparative evaluation: it has no method under test, no comparator arm, no model predictions, and no scientific efficacy claim. The only operational cohort-authority conditions it attests—assembling and deterministically sealing a 600-item long-context HaluEval summarization cohort—would be refuted if fewer than 600 unique documents survived filtering, if any document overlapped the 57 prior public rosters, if conditional token lengths fell outside the (512, 1024] window, if answer-length or prompt-length AUROC showed a strong length confound, if label materialization occurred before role sealing, or if owned gates or outside-checkout cold replay failed. (Downstream aggregation should also respect that `honest_verdict` and `verdict_class` here denote scaffolding readiness rather than empirical efficacy, as no model inference or evaluation occurred.)

## WAS THAT CHECKED
Not applicable to any comparative or scientific claim, because the artifact explicitly performs no inference, loads no model weights, contains no comparator arms or scored predictions, and leaves the evaluator vault unopened. The scaffolding and cohort-integrity checks themselves were run and recorded: token-length and 12-word shingle-overlap exclusions (`excluded_counts`, `eligible_count`), overlap scanning across 57 prior rosters (`prior_rosters_checked`, `prior_exposure_overlap_count`), length bounds (`gt512_fraction`, `max_token_length`), length-confound AUROCs (`answer_len_auroc`, `prompt_len_auroc`), class balance across `TRAIN240` / `CAL180` / `TEST180`, monotonic ordering of role sealing before label materialization, owned tests/lint/coverage gates, and `outside_checkout_cold_replay`. Two repository-wide checks in `health_run` (`historical_e2e` and `repository_health`) timed out, but `affects_gate` is explicitly `false`.

## EVIDENCE
- `"task_classification": "synthesis_only"`
- `"scientific_efficacy_measured": false`
- `"inference_substrate": "authenticated_gguf_vocabulary_only"`
- `"inference_substrate_class": "no_model_load"`
- `"forward_passes": 0`
- `"generated_tokens": 0`
- `"MODEL_SPECS": []`
- `"inference_invoked": false`
- `"inference_weights_loaded": false`
- `"role": "gguf_tokenizer_metadata_only"`
- `"vocab_only": true`
- `"evaluator_vault_unopened": true`
- `"summ_long_cohort_authority_ready_score": 1`
- `"honest_verdict": "complete_positive_v854_summ_long_cohort_authority"`
- `"verdict_class": "positive"`
- `"eligible_count": 842`
- `"total_item_count": 600`
- `"unique_document_count": 600`
- `"prior_rosters_checked": 57`
- `"prior_exposure_overlap_count": 0`
- `"gt512_fraction": 1.0`
- `"max_token_length": 1022`
- `"answer_len_auroc": 0.4801`
- `"prompt_len_auroc": 0.4827222222222222`
- `"roles_sealed_before_label_access": true`
- `"roles_sealed_timestamp_ns": 2402838785215718`
- `"label_materialization_timestamp_ns": 2402838785918789`
- `"pretraining_exposure_status": "unknown"`

## RECOMMENDATION
KEEP

## experiment_10154_v854_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
There is no scientific or comparative claim to refute: this is a capstone administrative reconciliation receipt with a blocked verdict. Its administrative status would be contradicted only if its own rows showed all upstream dependencies passing while declaring `blocked_v854_upstream_reconciliation`, if owned-code gates (`g1`–`g4`) were reported `true` while owned gate checks failed, or if it inferred scientific efficacy from administrative readiness despite blocked/missing upstream runs. The artifact itself lacks any model execution, evaluation rows, comparator baselines, or completed downstream measurement outcomes (experiments 10149–10151 were blocked at pre-gate and 10152 is missing); 7 entries in `gate_check_summary.checks` are elided and the artifact excerpt is truncated inside `musr_science_summary`.

## WAS THAT CHECKED
Yes, for administrative reconciliation consistency: `gate_check_summary.upstream_blockers` and `identity_issues` record the concrete upstream failures (experiment 10147 disqualified by `verifier_check` for missing `duration_s`, causing `musr_static_predictions_ready_score` to be `0` instead of `1` and blocking 10149, 10150, and 10151 at `conductor_pre_gate`, plus 10152 missing a producer). The visible owned-code checks (`owned_tests`, `ast_importer_check`, `ruff`) passed, while `health_run` timeouts (`historical_e2e`, `repository_health`) and upstream blockers are explicitly decoupled from owned readiness (`affects_gate: false`, `upstream_affects_owned_readiness: false`). No scientific or comparative claim was tested because no model was loaded and no measurements were taken; the 7 elided `gate_check_summary.checks` entries and fields after the truncation point in `musr_science_summary` could not be inspected in this excerpt.

## EVIDENCE
- `"honest_verdict": "blocked_v854_upstream_reconciliation"`
- `"claim_scope": "Administrative reconciliation only. No scientific success is inferred."`
- `"inference_substrate": "no_model_load_v854_capstone"`
- `"inference_substrate_class": "no_model_load"`
- `"MODEL_SPECS": []`
- `"generated_tokens": 0`
- `"g1": true`, `"g2": true`, `"g3": true`, `"g4": true`
- `"upstream_affects_owned_readiness": false`
- `"affects_gate": false`
- `"current_measurement": false`
- `"measured_outcome_available": false`
- `"scientific_success_inferred": false`
- `"honest_verdict": "complete_disqualified_v854_musr_prospective_static"`
- `"honest_verdict": "blocked_gate_check_failed"`
- `"honest_verdict": "blocked_missing_producer"`
- `"failed_field": "musr_static_predictions_ready_score"`
- `"blocked_reason": "actual=0 == expected=1"`
- `"Require stable G1-G4 and independent replication. Administrative readiness establishes no scientific efficacy."`
- `"Keep audit nulls, span and severity limits, and multiplicity controls. Qualification establishes no efficacy."`

## RECOMMENDATION
KEEP
