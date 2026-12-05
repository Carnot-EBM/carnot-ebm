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
| NO_CLAIM | 5 |
| SKIPPED_ALREADY_FLAGGED | 1 |

## experiment_9814_v829_dialogue_decision_audit.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
The v829 one-shot dialogue decision audit completed cleanly (`dialogue_audit_complete_score: 1`) and yielded an honest null (`honest_verdict: "complete_null_v829_dialogue_decision_audit"`, `independent_generalization_score: 0`), showing that the localized contrastive energy method fails to demonstrate statistically reliable independent generalization over the preregistered fair-primary baseline on unopened HaluEval/dialogue `TEST300`.

## WHAT WOULD REFUTE IT
This null verdict would be refuted if, on the unopened `TEST300` evaluation set, `localized_contrastive_energy` beat the serious preregistered fair-primary baseline (`probability_length_rich`) with strictly positive 95% paired-bootstrap confidence intervals on AUROC and Brier (and non-degenerate selective-acceptance risk), or if frozen cross-dataset transfer from HaluEval/general achieved certified target risk control on dialogue, or if the null were an artifact of an underpowered/degenerate test set where no method could show positive signal.

## WAS THAT CHECKED
Yes, directly in `paired_bootstrap_contrasts`, `cross_dataset_transfer_summary`, `crc_feasibility_phase_2606_29054`, `length_tertile_slices`, and `online_bootstrap_contrasts`:
1. **Could it have failed (been refuted)?** Yes. `TEST300` is balanced (`sample_size: 300`, `error_count: 150` across the three 100-item tertiles) and clearly has headroom to detect real differences: `localized_contrastive_energy` achieved strictly positive 95% CIs against weaker controls (`energy_donor` and `legacy_raw_energy`), and `adaptive_localized_energy` achieved strictly positive 95% CIs in the online evaluation. A positive result was genuinely possible, not blocked by construction.
2. **Who is the oracle?** Not circular (`verifier_is_oracle = false`); this is a pure CPU audit (`model_invoked: false`, `generated_tokens: 0`) scoring previously sealed predictions against external HaluEval/dialogue ground-truth labels.
3. **What did the model see?** Seals were authenticated strictly before opening `TEST300` labels (`authentication_monotonic_timestamp_ns` precedes `label_open_monotonic_timestamp_ns`), with no fitting, threshold selection, or model inference on test data.
4. **What would a real rival do?** The serious fair-primary rival `probability_length_rich` (`fair_primary: true`, `preregistered_gate_control: true`) is included and ties `localized_contrastive_energy` (both AUROC and Brier 95% CIs straddle zero), while `combined_rich` slightly outperforms it on point estimates. The audit appropriately refuses to claim independent generalization from beating only `energy_donor` or `legacy_raw_energy`. Cross-dataset frozen transfer also loses decisively to dialogue-fit models and certifies zero items at all target risk levels.
5. **Which rows count?** All 300 queries are accounted for across `short`/`medium`/`long` tertiles and `online_arm_metrics`; empty acceptance sets are explicitly recorded as `"undefined_no_accepted_items"` (never silently coerced to zero), and non-gate diagnostics (`crc_feasibility_phase_2606_29054`, `cross_dataset_transfer_summary`, `length_tertile_slices`, `deferred_reference_leads`, and `health_run`, where `repository_health` timed out) all carry `"affects_gate": false`.

Note two caveats from the artifact: `online_arm_signal` records `"adaptive_localized_energy": true` (beating `frozen_general_prior` and `adaptive_probability_length_rich` on AUROC and Brier with delayed online feedback, though accepting only 2 of 300 items and abstaining on 297), and the artifact JSON is truncated after the fourth entry of `paired_bootstrap_contrasts`, so top-level `static_arm_metrics` and the explicit gate-aggregation block that maps `online_arm_signal` into the `complete_null` token are not present in the excerpt. Even so, the preregistered static fair-primary contrast is present in full and unambiguously null, supporting `independent_generalization_score: 0` and the conservative null verdict.

## EVIDENCE
- Headline verdict and scores: `"honest_verdict": "complete_null_v829_dialogue_decision_audit"`, `"independent_generalization_score": 0`, `"dialogue_audit_complete_score": 1`
- Seal-before-open ordering and no-inference audit: `"authentication_monotonic_timestamp_ns": 1736521762570967`, `"label_open_monotonic_timestamp_ns": 1736521765201408`, `"model_invoked": false`, `"generated_tokens": 0`, `"methodology": "Authenticate frozen admission and prediction seals before a single evaluator read; shared paired independent-query bootstrap; no fitting, selection, model loads or forward calls. Undefined accepted risk cannot pass. All descriptive slices and paper leads are excluded from scientific gates."`
- Fair-primary static contrast (`paired_bootstrap_contrasts`): `"treatment": "localized_contrastive_energy"`, `"control": "probability_length_rich"`, `"fair_primary": true`, `"preregistered_gate_control": true`, `"draws": 10000`, `"sampling_unit": "independent TEST300 query"`, `auroc` `"point": 0.007244444444444387` with `ci95` `[-0.031295797465327554, 0.04506177111663417]`, `brier` `"point": 0.003016649833027296` with `ci95` `[-0.010998952286288628, 0.01690763915128365]`
- Contrast against `combined_rich`: `"control": "combined_rich"`, `auroc` `"point": -0.013911111111111096` with `ci95` `[-0.041198226183464616, 0.012020343660968711]`, `brier` `"point": -0.004444515040349678` with `ci95` `[-0.014457535265641693, 0.005317497457923801]`
- Proof of statistical detectability on weaker controls: `"control": "energy_donor"` with `auroc` `"point": 0.2537333333333333` (`[0.16647380499518658, 0.34087190010395607]`) and `"control": "legacy_raw_energy"` with `auroc` `"point": 0.0543555555555556` (`[0.011961958413536988, 0.09775465509402377]`)
- Cross-dataset transfer null: `"treatment": "frozen_general_localized_transfer"` vs `"control": "localized_contrastive_energy"` `auroc` `"point": -0.2773777777777778`, `"treatment": "frozen_general_combined_transfer"` vs `"control": "combined_rich"` `auroc` `"point": -0.3315111111111111`, `"calibration_certified": false`, `"target_certificate_claimed": false`, `"accepted_error": "undefined_no_accepted_items"`
- Online signal and tiny acceptance coverage: `"online_arm_signal"` has `"adaptive_localized_energy": true`, `"adaptive_kan_tsl": false`, `"adaptive_scale_bias": false`; in `online_arm_metrics`, `adaptive_localized_energy` has `"accepted_count": 2`, `"abstain": 297`, `"reject": 1`, `"sample_size": 300`, `"error_count": 150`
- Non-gate isolation: `"affects_gate": false` on `crc_feasibility_phase_2606_29054`, `cross_dataset_transfer_summary`, `length_tertile_slices`, `deferred_reference_leads`, and `health_run`

## RECOMMENDATION
KEEP

## experiment_9815_v829_dialogue_complete_cost.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
Running frozen V829 static/SCRC and online heads across three fresh single-GPU native Qwen3.8-27B processes on the first 100 sealed HaluEval/dialogue TEST300 items achieves exact native probability parity and yields a complete measured end-to-end service and adaptation-guard cost inventory, with no claim of TEST efficacy or local external-hardware acceleration.

## WHAT WOULD REFUTE IT
Any of the following observations in the artifact's own data would falsify the claim:
1. Cross-process or reference probability divergence (`max_cross_process_prob_diff > 0.0`, `exact_expected_match_rate < 1.0`, or probability disagreement between `warm_uncached` and `cached_head_only` on the same item).
2. Incomplete or failed live-GPU execution (`model_invoked: false`, `forward_calls_completed < 200` per process, `forward_calls_failed > 0`, `oom_count > 0`, `telemetry_complete: false`, or missing `rows` for `n = 300` per boundary).
3. Adaptation-guard interference, checkpoint corruption, or test-set leakage (`noninterference: false`, `readback_exact: false`, or `test_label_access_count > 0`).
4. Inconsistent clock accounting (component clocks failing to sum to `complete_clock_s`, or Amdahl fractions inconsistent with `1/(1-f)`).
5. Failing milestone-owned gates (`owned_pytest`, `ruff`, or `coverage_combine` failing).

Note: the provided artifact excerpt elides 597 of 600 `per_unit_rows`, 12 of 15 `adaptation_guard_overhead.rows`, 8 of 11 `gate_check_summary` entries, and truncates inside `runtime_evidence` process 1 (omitting process 2's detailed `runtime_evidence` block), so individual elided rows cannot be independently re-summed from this excerpt alone; additionally, the non-gating full-repo `repository_health` pytest run timed out rather than completing.

## WAS THAT CHECKED
Yes, across the live-GPU runtime receipts, parity aggregates, cost inventories, adaptation-guard run, and owned gates:
1. Could it have failed? Yes. Three independent fresh GPU1 processes (`process-0`, `process-1`, `process-2`) each cold-loaded the 27B GGUF model and executed 200 live teacher-forced forwards (`model_load_no_generation` matches `requested_inference_substrate_class`); floating-point nondeterminism, memory-clear state leakage, or head-serialization bugs would have broken `max_cross_process_prob_diff = 0.0` or `exact_expected_match_rate = 1.0`. Adaptation checkpoint readback, guard noninterference, and test-label isolation were explicitly checked and passed.
2. Who is the oracle? `verifier_is_oracle` is `false`, and no verifier efficacy or local speedup value claim is made (`claim_scope` explicitly excludes TEST efficacy and local external-hardware acceleration; `local_speedup_claim` is `false` on both `amdahl_ceiling_summary` and `external_hardware_operation_map`; `individual_paper_cost_s` is `null`).
3. What did the model see? Sealed TEST300 items were scored with frozen V829 heads without label access (`test_label_access_count = 0`), while adaptation overhead ran on released TRAIN450/CAL150 blocks, and no generalization claim is made.
4. What would a real rival do? Because no accuracy or local-speedup superiority claim is made, the relevant comparisons are live native `warm_uncached` vs `cached_head_only` cost (`1.289s` vs `0.00106s`), component cost shares (`91.81%` frozen LLM vs `5.98%` statistics and heads), and cross-process/reference parity; all are measured directly rather than against straw-man arms.
5. Which rows count? Both `warm_uncached` and `cached_head_only` report `n = 300` and `absolute_metric = 300`, visible `per_unit_rows` carry `status = "completed"`, and all three `current_work_receipts` report `200` completed forwards with `0` failures/cancellations. The only failing check in the artifact is `health_run` (`repository_health`, timed out at `575.88s`), which is explicitly marked `affects_gate = false` under `gate_policy = "current_milestone_only_v1"` while `owned_pytest`, `older_service_cost`, `ruff`, and `coverage_combine` (`100.0%` owned statement coverage) all passed.

## EVIDENCE
- `honest_verdict`: `"complete_positive_v829_dialogue_complete_cost"`
- `claim_scope`: `"native probability parity and measured service cost only; no TEST efficacy or local external-hardware acceleration claim"`
- `exact_expected_match_rate`: `1.0`
- `max_cross_process_prob_diff`: `0.0`
- `cost_inventory_ready_score`: `1`, `adaptation_cost_ready_score`: `1`
- `rows`: `boundary` `"warm_uncached"` (`n`: `300`, `absolute_metric`: `300`, `mean_wall_time_s`: `1.2893977252480187`, `wall_time_s`: `386.8193175744056`) and `boundary` `"cached_head_only"` (`n`: `300`, `absolute_metric`: `300`, `mean_wall_time_s`: `0.0010607738902997613`, `wall_time_s`: `0.3182321670899284`)
- `amdahl_ceiling_summary`: `"frozen_LLM"` (`measured_fraction`: `0.9181242953945453`, `amdahl_ceiling`: `12.213635349079835`, `local_speedup_claim`: `false`) and `"statistics_and_heads"` (`measured_fraction`: `0.0597941097643113`, `amdahl_ceiling`: `1.06359682531804`, `local_speedup_claim`: `false`)
- `adaptation_guard_overhead`: `complete_clock_s`: `5.222764348`, `directory_fsync`: `5.025442066`, `noninterference`: `true`, `readback_exact`: `true`, `test_label_access_count`: `0`, `updates`: `75`, `individual_paper_cost_s`: `null`, `scope`: `"five exported residual families; fifteen released blocks; descriptive shared guard bundle; no paper reproduction or coverage certificate"`
- `current_work_receipts`: `"process-0"`, `"process-1"`, `"process-2"` each report `model_invoked`: `true`, `model_loads_completed`: `1`, `forward_calls_completed`: `200`, `forward_calls_failed`: `0`, `inference_substrate_class`: `"model_load_no_generation"` (matching `requested_inference_substrate_class`: `"model_load_no_generation"`)
- `runtime_evidence`: `oom_count`: `0`, `telemetry_complete`: `true`, `error`: `null`
- `external_hardware_operation_map`: `evidence_class`: `"external_estimate_only"`, `local_speedup`: `null`, `local_speedup_claim`: `false`
- `gate_check_summary` and `owned_statement_coverage`: `"owned_pytest"` (`passed`: `true`, `exit_code`: `0`), `"ruff"` (`passed`: `true`), `"coverage_combine"` (`passed`: `true`), `percent_covered`: `100.0`
- `health_run`: `affects_gate`: `false`, `passed`: `"older_service_cost"`, `failed`: `"repository_health"`, `timed_out`: `true`, `gate_policy`: `"current_milestone_only_v1"`

## RECOMMENDATION
KEEP

## experiment_9816_v829_dialogue_rust_parity.json

**SKIPPED_ALREADY_FLAGGED**

## experiment_9817_v829_halueval_qa_cohort_authority.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a scaffolding, cohort-sealing, and pre-registration receipt artifact making no comparative or empirical efficacy claim; the preregistered hypothesis comparing `localized_contrastive_energy` against `probability_length_rich` is explicitly deferred and this artifact lacks model inference outputs, comparator arm scores, and opened evaluator labels. For the operational readiness receipt itself, refutation would consist of a sealing-order violation (evaluator labels opened or accessed before the public seal), nonzero source-ID or prose-shingle overlap with exposed files, inconsistent candidate/exclusion/role counts, accidental model weight loading or token generation, or a failed milestone gate.

## WAS THAT CHECKED
Not applicable for a comparative scientific claim, because no detector efficacy or model evaluation is run here. For the artifact's own cohort-authority integrity checks, yes: `preconditions_checked` verifies dataset, model, public-seal, and prior dialogue-authority SHA-256 digests; `excluded_counts` (1,107 duplicates, 441 exposure, 0 tokens) plus `eligible_candidate_count` (8,452) accounts cleanly for 10,000 rows, yielding `item_count` 900 across `TRAIN450` (450), `CAL150` (150), and `TEST300` (300); `source_id_overlap_count` and `prose_shingle_overlap_count` are 0; `phase_timings_s` shows `public_seal` (1054.74s) preceding `evaluator_seal` (1054.78s) with `roles_sealed_before_label_access` true and `evaluator_labels_unopened` true; `target_model` and `current_work_receipts` confirm tokenizer metadata only with zero generated tokens; and `gate_check_summary` plus `owned_statement_coverage` (100.0%) confirm passing milestone gates. Note that 8 entries in `gate_check_summary` and 897 entries in `rows`/`per_unit_rows` are elided in this view, and the non-gating `health_run` (`affects_gate`: false under `gate_policy`: `current_milestone_only_v1`) records `repository_python` failing with returncode `-15` and empty `observed_test_failures`.

## EVIDENCE
- `task_classification`: `"synthesis_only"`
- `honest_verdict`: `"complete_positive_v829_halueval_qa_cohort_authority"`, `verdict_class`: `"positive"`, `qa_cohort_authority_ready_score`: `1`
- `methodology`: `"Authenticated HaluEval/qa text. CPU GGUF vocabulary metadata read; no inference weights loaded and exact dual-template tokenization. No forward pass or generation. Public roles sealed before evaluator label derivation; evaluator vault never opened; no detector efficacy measured."`
- `scientific_scores`: `"pre-registered only; no efficacy score measured by this authority"`
- `inference_substrate_class`: `"no_model_load"`, `MODEL_SPECS`: `[]`, `generated_tokens`: `0`
- `inference_invoked`: `false`, `inference_weights_loaded`: `false`, `role`: `"gguf_tokenizer_metadata_only"`, `operation`: `"embedded_tokenizer_metadata_read"`
- `roles_sealed_before_label_access`: `true`, `evaluator_labels_unopened`: `true`
- `eligible_candidate_count`: `8452`, `item_count`: `900`, `source_id_overlap_count`: `0`, `prose_shingle_overlap_count`: `0`
- `gate_policy`: `"current_milestone_only_v1"`, `affects_gate`: `false`, `"repository_python"`, `returncode`: `-15`

## RECOMMENDATION
KEEP

## experiment_9818_v829_qa_logits_a.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a data-collection receipt and scaffolding artifact for Shard A logit extraction (`qa_logits_a`), not a comparative or efficacy study; it opens no labels, trains no model, and tests no method against a baseline. Any efficacy or comparative claim is absent (and would require opening labels and testing against a serious rival baseline). The only falsifiable operational assertion in the receipt is shard collection integrity and determinism, which would be refuted by failed or missing forward passes (`forward_calls_failed > 0` or `forward_calls_completed != 610`), non-zero logit drift across end-of-shard repeat spot checks (`spot_check_max_abs_logit_error > 0.0` or any `spot_check_rows` entry with `passed: false`), non-zero `label_access_count` or `generated_tokens`, incomplete item rows (`status != "completed"`), or a non-null `measurement_error`.

## WAS THAT CHECKED
Yes, for collection integrity only; no comparative or efficacy evaluation was run or claimed. The artifact checks and logs 1 completed model load and 610 completed forward passes (600 collection forwards across 300 items plus 10 spot-check forwards across 5 end-of-shard repeats at `selection_order` 0, 60, 120, 180, and 240, all with `max_abs_logit_error` of 0.0 and `passed: true`), zero label access (`label_access_count: 0`, `label_files_unopened: true`), zero token generation (`generated_tokens: 0`), `measurement_error: null`, and live GPU telemetry on GPU 1. Note that `health_run` timed out on `repository_health` (`exit_code: -9`, `passed: false`), though `health_run.affects_gate` is `false` under `gate_policy: "current_milestone_only_v1"`. Notice also that 297 of 300 `rows` / `per_unit_rows` and 7 of 10 `gate_check_summary` entries are elided in the provided excerpt.

## EVIDENCE
- `methodology`: `"Live frozen GPU1 Qwen3.8-27B full-vocabulary dual-pass logits; literal sealed conditional Knowledge/Question/Assistant response and unconditional Assistant response templates; right pad512, memory_clear before every forward, zero generation and label access; exact Exp9817 float64 vectors; every tenth item archived; five end-of-shard repeats. Readiness describes collection integrity; no efficacy cl...(404 chars)"`
- `honest_verdict`: `"complete_positive_v829_qa_logits_a"`, `verdict_class`: `"positive"`, `qa_logits_a_ready_score`: `1`
- `label_access_count`: `0`, `label_files_unopened`: `true`, `generated_tokens`: `0`, `inference_substrate_class`: `"model_load_no_generation"`
- `small_ebm_training` -> `performed`: `false`
- `item_count`: `300`, `forward_count`: `600`, `spot_check_forward_count`: `10`, `raw_pair_archive_count`: `30`
- `invocation_counts` -> `model_loads_completed`: `1`, `forward_calls_attempted`: `610`, `forward_calls_completed`: `610`, `forward_calls_failed`: `0`, `generation_calls_attempted`: `0`
- `spot_check_max_abs_logit_error`: `0.0`, `spot_check_rows` (`selection_order`: `0`, `60`, `120`, `180`, `240`; `max_abs_logit_error`: `0.0`, `passed`: `true`)
- `per_unit_rows` / `rows`: `absolute_metric`: `1.0`, `status`: `"completed"`, `measurement_error`: `null`
- `gate_policy`: `"current_milestone_only_v1"`, `health_run` -> `affects_gate`: `false`, `failed` containing `"repository_health"`, `timed_out`: `true`, `exit_code`: `-9`

## RECOMMENDATION
KEEP

## experiment_9819_v829_qa_logits_b.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a shard-collection and readiness receipt artifact, not a comparative or efficacy evaluation; it lacks labels, model-vs-baseline comparators, and downstream detection metrics, so it cannot support an efficacy claim. The only operational assertion it records (collection integrity and determinism for QA shard B) would be refuted by failed or incomplete forward passes, non-zero logit drift on end-of-shard repeat spot checks, nonzero label access or token generation, missing shard/archive outputs, or failing owned validation gates.

## WAS THAT CHECKED
Yes, for collection integrity: live GPU execution and call counts were checked in `current_work_receipts` and `gpu_telemetry` (610 of 610 forwards completed with 0 failures and 1 completed model load); repeatability was checked across 5 end-of-shard repeats in `spot_check_rows` (all `passed: true` with `max_abs_logit_error: 0.0`); label and generation isolation were checked via `label_access_count`, `preconditions_checked.label_files_unopened`, and `generated_tokens`; and owned code checks were recorded in `gate_check_summary` and `owned_statement_coverage` (`100.0%`). The broader `health_run` recorded a timeout on `repository_health` (`exit_code: -9`, `timed_out: true`), explicitly configured as non-gating (`affects_gate: false`). No comparative baseline or efficacy test was checked because the artifact lacks labels and makes no comparative or efficacy claim.

## EVIDENCE
- `"honest_verdict": "complete_positive_v829_qa_logits_b"`
- `"verdict_class": "positive"`
- `"qa_logits_b_ready_score": 1`
- `Readiness describes collection integrity; no efficacy cl...(404 chars)`
- `"inference_substrate_class": "model_load_no_generation"`
- `"label_access_count": 0`
- `"label_files_unopened": true`
- `"generated_tokens": 0`
- `"small_ebm_training"` with `"performed": false`
- `"item_count": 300`, `"forward_count": 600`, `"spot_check_forward_count": 10`, `"raw_pair_archive_count": 30`
- `"forward_calls_attempted": 610`, `"forward_calls_completed": 610`, `"forward_calls_failed": 0`
- `"spot_check_max_abs_logit_error": 0.0`
- `"max_abs_logit_error": 0.0`, `"passed": true` (in `spot_check_rows`)
- `"absolute_metric": 1.0`, `"status": "completed"` (in `per_unit_rows` and `rows`)
- `"measurement_error": null`
- `"percent_covered": 100.0` (in `owned_statement_coverage`)
- `"affects_gate": false`, `"gate_policy": "current_milestone_only_v1"`, `"name": "repository_health"`, `"exit_code": -9`, `"timed_out": true` (in `health_run`)

## RECOMMENDATION
KEEP

## experiment_9820_v829_qa_logits_c.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a blinded logit-collection and integrity receipt artifact (`exp9820-qa-logits-c`), not a comparative or efficacy evaluation, so no comparative or model-value claim is made; efficacy, baseline rivalry, and generalization checks are intentionally absent and belong to downstream scoring experiments. The only operational assertion recorded—collection integrity and shard readiness—would be refuted by failed or incomplete forwards (`forward_calls_failed > 0` or `forward_calls_completed < 610`), uncompleted shard items (`status` other than `"completed"` or `item_count < 300`), non-zero logit drift on end-of-shard determinism repeats (`spot_check_max_abs_logit_error > 0.0` or a spot-check with `passed: false`), label leakage (`label_access_count > 0` or `label_files_unopened: false`), unexpected token generation (`generated_tokens > 0`), or failures in gating validation checks.

## WAS THAT CHECKED
Yes, for collection integrity. In `current_work_receipts[0].invocation_counts`, all 610 forward calls (600 collection + 10 spot-check) completed with 0 failures and 0 generation calls; `item_count` matches `sample_size_budget.planned_items` (300) and `raw_pair_archive_count` matches `planned_raw_pairs` (30); all five `spot_check_rows` (`selection_order` 0, 60, 120, 180, 240) recorded `max_abs_logit_error: 0.0` and `passed: true`; `label_access_count` is 0 with `preconditions_checked.label_files_unopened: true`; `measurement_error` is `null`; and the shown gating checks (`owned_pytest`, `ruff`, `format`) passed with 100.0% owned statement coverage. (Note: 297 of 300 rows and 7 of 10 gate checks are elided in this summary view, and the non-gating `health_run` entry `repository_health` timed out with `exit_code: -9` while marked `affects_gate: false` under `current_milestone_only_v1`.) No comparative efficacy, oracle, or baseline check was run, consistent with the artifact's stated scope.

## EVIDENCE
- `methodology`: `"Readiness describes collection integrity; no efficacy cl...(404 chars)"`
- `honest_verdict`: `"complete_positive_v829_qa_logits_c"`, `verdict_class`: `"positive"`, `qa_logits_c_ready_score`: `1`
- `inference_substrate_class`: `"model_load_no_generation"`, `generated_tokens`: `0`, `label_access_count`: `0`, `label_files_unopened`: `true`, `verifier_is_oracle`: `false`
- `small_ebm_training` -> `performed`: `false`
- `item_count`: `300`, `forward_count`: `600`, `spot_check_forward_count`: `10`, `raw_pair_archive_count`: `30`
- `invocation_counts` -> `forward_calls_attempted`: `610`, `forward_calls_completed`: `610`, `forward_calls_failed`: `0`, `generation_calls_attempted`: `0`
- `spot_check_max_abs_logit_error`: `0.0`, `spot_check_rows` -> `max_abs_logit_error`: `0.0`, `passed`: `true`
- `rows` -> `status`: `"completed"`, `absolute_metric`: `1.0`
- `gate_policy`: `"current_milestone_only_v1"`, `health_run` -> `affects_gate`: `false`, `failed`: `["repository_health"]`, `timed_out`: `true`

## RECOMMENDATION
KEEP

## experiment_9821_v829_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a synthesis-only administrative reconciliation receipt making no comparative scientific or modeling claim (no models loaded, no inference run, zero independent experimental groups, and no new empirical measurements). If downstream consumers misread `complete_positive_v829_reconciliation` / `verdict_class: positive` as a scientific win, that reading would be refuted by the artifact's own preserved upstream nulls (`dialogue_science_outcome` from Exp9814, `victris_v30` from Exp9811), upstream block (`dialogue_rust_parity` from Exp9816), `independent_generalization_score: null`, and `current_science_paper_ready: false`. As an administrative receipt, it would be refuted by missing or unauthenticated upstream inputs, failed owned-code gate checks, or silently flipping upstream nulls/blocks into passes. Note also that 10 of 13 entries in `outcome_rows`/`per_unit_rows`/`rows` and 7 of 10 entries in `gate_check_summary` are elided in this view, and the two non-gating `health_run` suites (`historical_e2e` and `repository_health`) timed out rather than passing.

## WAS THAT CHECKED
Yes, for administrative reconciliation: `preconditions_checked` verifies `authenticated_inputs: true`, `missing_upstream_slots: []`, and `historical_python_imported: false`; the visible `gate_check_summary` checks (`owned_tests`, `zero_preexisting_importers`, `ruff`) passed with 100% `owned_statement_coverage`; and upstream nulls and blocks are explicitly preserved in `continuation_decisions` and domain summaries with `current_measurement: false` and `current_science_paper_ready: false`. No comparative empirical evaluation or rival-baseline check was performed because none is claimed; the artifact lacks un-elided visibility into 10 of 13 outcome rows and 7 of 10 gate checks, and the non-gating repo-wide `health_run` checks (`historical_e2e`, `repository_health`) both failed by timeout (`affects_gate: false`).

## EVIDENCE
- `task_classification`: `"synthesis_only"`
- `claim_scope`: `"Administrative reconciliation only; upstream nulls, blocks and missing measurements remain unchanged."`
- `honest_verdict`: `"complete_positive_v829_reconciliation"`, `verdict_class`: `"positive"`, `reconciliation_ready_score`: `1`
- `current_science_paper_ready`: `false`
- `MODEL_SPECS`: `[]`, `inference_substrate_class`: `"no_model_load"`, `target_model`: `"not_applicable_no_model_load"`
- `operation`: `"authenticate_and_reconcile_twelve_upstream_slots"`, `forward_calls`: `0`, `generated_tokens`: `0`, `model_loads`: `0`
- `sample_size_budget`: `unit`: `"administrative outcome slots"`, `effective_independent_groups`: `0`, `attempted`: `13`, `completed`: `13`, `failed`: `0`
- `current_measurement`: `false` on `dialogue_cost_summary`, `dialogue_rust_parity_summary`, `dialogue_science_summary`, `qa_cohort_and_shards_summary`, `shifted_learning_summary`, and `victris_summary`
- `scientific_success_inferred`: `false`
- `dialogue_science_summary` `disposition`: `"null"`; `victris_summary` `disposition`: `"null"`; `dialogue_rust_parity_summary` `disposition`: `"blocked"`, `dialogue_rust_parity_ready_score`: `0`
- `science_operands`: `independent_generalization_score`: `null`
- `preconditions_checked`: `authenticated_inputs`: `true`, `missing_upstream_slots`: `[]`, `gate_scope`: `"current_owned_code_only"`
- `health_run`: `affects_gate`: `false`, `passed`: `[]`, with `"historical_e2e"` and `"repository_health"` having `passed`: `false`, `timed_out`: `true`, `exit_code`: `-9`

## RECOMMENDATION
KEEP
