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
| CLAIM_SUPPORTED | 3 |
| NO_CLAIM | 5 |

## experiment_9827_v830_qa_decision_audit.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
On the sealed V830 HaluEval/qa TEST300 decision audit, the candidate energy-based hallucination detector (`localized_contrastive_energy` / `adaptive_localized_energy`) fails to outperform the matched probability-and-length baseline (`probability_length_rich` / `adaptive_probability_length_rich`), yielding an honest complete null verdict (`complete_null_v830_qa_decision_audit`, `independent_generalization_score` = 0).

## WHAT WOULD REFUTE IT
The null verdict would be refuted if the candidate energy arm beat its matched serious rival (`probability_length_rich` in the static primary contrast or `adaptive_probability_length_rich` in the online contrast) on sealed TEST300 with paired 95% bootstrap confidence intervals strictly above zero on AUROC and Brier score without worsening accepted error or coverage—or if a passing `fair_primary` contrast or gate result existed in the truncated tail of the artifact. It would also be undermined if the null were forced by pre-opening label leakage or a degenerate/uncheckable evaluation design.

## WAS THAT CHECKED
Yes. Frozen predictions were authenticated before the single label opening (`authentication_monotonic_timestamp_ns` precedes `label_open_monotonic_timestamp_ns`), on a balanced 300-query test set (`sample_size: 300`, `error_count: 150`) with 10,000 shared paired bootstrap draws and an independent ground-truth oracle (`verifier_is_oracle = false`).
- In `paired_bootstrap_contrasts`, the `fair_primary: true` contrast (`localized_contrastive_energy` vs `probability_length_rich`) was checked and came out null, with negative point estimates and 95% CIs straddling zero on both AUROC and Brier. The `legacy_raw_energy` contrast (`fair_primary: false`) also straddles zero on both metrics.
- In `online_bootstrap_contrasts` and `online_arm_metrics`, `adaptive_localized_energy` was checked against the matched adaptive rival `adaptive_probability_length_rich`: the AUROC 95% CI straddles zero, the Brier 95% CI is strictly negative (favoring the baseline), and the baseline also achieves higher accepted coverage (0.46 vs 0.41) and lower accepted error (0.00725 vs 0.00813).
- Positive contrasts against weaker/frozen/legacy comparators (`energy_donor`, `frozen_dialogue_prior`, `adaptive_kan_tsl_1d_legacy`) and descriptive-only sections (`cross_dataset_transfer_summary`, `crc_feasibility_phase_2606_29054`, `length_tertile_slices`) are explicitly excluded from gating and are not overclaimed.
- What the excerpt lacks: the artifact text is truncated mid-entry inside `paired_bootstrap_contrasts`, omitting any top-level fields alphabetically after it (such as any top-level static arm summary or gate-evaluation block), though all three 100-item `length_tertile_slices` static summaries are present and corroborate the null.

## EVIDENCE
- `"honest_verdict": "complete_null_v830_qa_decision_audit"`
- `"independent_generalization_score": 0`
- `"authentication_monotonic_timestamp_ns": 1769402091914299` and `"label_open_monotonic_timestamp_ns": 1769402095185904`
- In `"paired_bootstrap_contrasts"`: `"treatment": "localized_contrastive_energy"`, `"control": "probability_length_rich"`, `"fair_primary": true`, `"direction": "positive favors treatment"`, `"draws": 10000`, `"sampling_unit": "independent TEST300 query"`
  - AUROC: `"point": -0.0016444444444444484`, `"lower": -0.004713821186423883`, `"upper": 0.0003555555555555534`
  - Brier: `"point": -0.0003602012491334336`, `"lower": -0.004891228146662905`, `"upper": 0.005395226391618354`
- In `"paired_bootstrap_contrasts"` (non-primary weak comparator): `"control": "energy_donor"`, `"fair_primary": false`
- In `"online_bootstrap_contrasts"`: `"treatment": "adaptive_localized_energy"`, `"control": "adaptive_probability_length_rich"`
  - AUROC: `"point": 0.003466666666666729`, `"lower": -0.002451463836798129`, `"upper": 0.01230096603524339`
  - Brier: `"point": -0.010220934665470312`, `"lower": -0.018667119201069483`, `"upper": -0.002658156673444296`
- In `"online_arm_metrics"`:
  - `"adaptive_localized_energy"`: `"accepted_coverage": 0.41`, `"accepted_error": 0.008130081300813009`, `"brier": 0.027446410855701917`, `"error_count": 150`, `"sample_size": 300`
  - `"adaptive_probability_length_rich"`: `"accepted_coverage": 0.46`, `"accepted_error": 0.007246376811594203`, `"brier": 0.017225476190231605`
- In `"cross_dataset_transfer_summary"` and `"crc_feasibility_phase_2606_29054"`: `"affects_gate": false`, `"descriptive_only": true`, `"target_certificate_claimed": false`

## RECOMMENDATION
KEEP

## experiment_9828_v830_qa_complete_cost.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
Three fresh sequential exclusive-GPU1 native `Qwen3.8-27B` (`Q4_K_M`) processes achieve exact probability parity and zero cross-process drift on 100 sealed HaluEval/qa TEST300 items while producing complete, non-interfering, readback-exact service and adaptation-guard cost measurements with zero test-label access and no efficacy or local hardware-acceleration claim.

## WHAT WOULD REFUTE IT
Any of the following observations in this artifact's own data would falsify the claim:
1. Native probability parity failure (`exact_expected_match_rate < 1.0`) or cross-process non-determinism (`max_cross_process_prob_diff > 0.0`) across the three fresh GPU1 processes.
2. Incomplete or failed live forward passes (`completed_forwards < intended_forwards`, nonzero `forward_calls_failed`, or `model_loads_failed > 0`).
3. Monitor interference with the Exp9826 six-arm adaptation loop (`noninterference: false`), durable checkpoint mismatch (`readback_exact: false`), incomplete adaptation blocks (`completed_blocks < 15`), or sealed test-label leakage (`test_label_access_count > 0`).
4. Current-milestone gate failures (`owned_pytest`, `ruff`, or coverage checks failing) or any unsupported efficacy, generalization, coverage-certification, or local external-hardware speedup claim smuggled under the positive verdict. (Note: the artifact does not define a numeric pass/fail latency threshold for service cost and does not disaggregate per-monitor costs—both `individual_paper_cost_s` and `individual_operation_cost_s` are null—so it cannot support a claim of hitting a specific SLA or isolating individual monitor runtimes, neither of which it claims.)

## WAS THAT CHECKED
Yes, across all falsifiable dimensions of the scoped claim:
1. **Parity and cross-process determinism**: Checked in live GPU execution across three fresh processes (`current_work_receipts` for `process-0`, `process-1`, `process-2`, 200 completed forwards each, 600 total) and 6,600 probability comparisons (`sample_size_budget`), yielding `exact_expected_match_rate: 1.0` and `max_cross_process_prob_diff: 0.0` with `verifier_is_oracle: false`.
2. **Service cost and telemetry**: Checked via `cold_model_load_timings_s`, `rows` and `per_unit_rows` (`warm_uncached` vs `cached_head_only`, `n: 300` each across 100 independent questions × 3 fresh processes), `gpu_telemetry` (609 readings), and `amdahl_ceiling_summary` (with `local_speedup_claim: false` on every Amdahl and external hardware row).
3. **Adaptation overhead, noninterference, readback, and label hygiene**: Checked in `adaptation_guard_overhead` over 15 causal blocks / 90 updates (`noninterference: true`, `readback_exact: true`, `test_label_access_count: 0`, `complete_clock_s: 10.912s`, `guard_bundle: 0.094s`), with all four monitors explicitly disclaimed as non-certifying heuristics (`target_certificate_claimed: false`) and no held-out generalization claimed for reused training feedback.
4. **Gates and repo health**: Checked in `gate_check_summary` (`owned_pytest`, `coverage_combine`, `ruff` all passed; 100.0% statement coverage on owned files) and `health_run` (`historical_health` passed; repo-wide `repository_health` timed out at 476.39s with `exit_code: -9`, transparently recorded as `affects_gate: false` under `gate_policy: "current_milestone_only_v1"`).

## EVIDENCE
- `"honest_verdict": "complete_positive_v830_qa_complete_cost"`
- `"verdict_class": "positive"`
- `"claim_scope": "Native probability parity and measured service cost; no TEST efficacy or local external-hardware acceleration claim."`
- `"verifier_is_oracle": false`
- `"exact_expected_match_rate": 1.0`
- `"max_cross_process_prob_diff": 0.0`
- `"completed_forwards": 600`, `"intended_forwards": 600`, `"fresh_processes": 3`, `"independent_questions": 100`, `"probability_comparisons": 6600`
- `"forward_calls_completed": 200`, `"forward_calls_failed": 0`
- `"boundary": "warm_uncached"`, `"mean_wall_time_s": 1.2740105481341406`
- `"boundary": "cached_head_only"`, `"mean_wall_time_s": 0.0006854930865140359`
- `"component": "frozen_LLM"`, `"measured_fraction": 0.9238488512206109`, `"amdahl_ceiling": 13.1317782598003`
- `"component": "statistics_and_heads"`, `"measured_fraction": 0.02929085806077976`, `"amdahl_ceiling": 1.0301747009431315`
- `"local_speedup_claim": false`
- `"complete_clock_s": 10.912048739000001`, `"durable_six_arm_learning": 10.804215593`, `"guard_bundle": 0.0941672`, `"released_CAL_and_designs": 0.013665946`
- `"noninterference": true`, `"readback_exact": true`, `"completed_blocks": 15`, `"updates": 90`, `"test_label_access_count": 0`
- `"target_certificate_claimed": false`, `"individual_operation_cost_s": null`, `"individual_paper_cost_s": null`
- `"name": "owned_pytest"`, `"passed": true`, `"percent_covered": 100.0`
- `"gate_policy": "current_milestone_only_v1"`, `"affects_gate": false`, `"name": "repository_health"`, `"timed_out": true`

## RECOMMENDATION
KEEP

## experiment_9829_v830_qa_rust_parity.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
The standalone Rust binary achieves numerical float64 scoring parity and full decision-rule agreement with the Python implementation and sealed Exp9825 predictions across all 4 frozen QA heads and 900 items, while passing all current-milestone code and test gates.

## WHAT WOULD REFUTE IT
Any non-zero or above-tolerance probability divergence between the Rust binary and either the Python scorer (`max_abs_prob_diff` across any head or split) or the independently sealed Exp9825 predictions (`sealed_max_abs_prob_diff`, `sealed_test300.max_abs_prob_diff`); any decision-rule disagreement (`agreement_rate < 1.0`) across `exp9817` or the three CAL150 selective rules; a failed float JSON roundtrip; a failing Rust build, test, clippy, or owned pytest gate; or evidence that labels were opened or that the claim was overextended to model efficacy or end-to-end acceleration. Note that the artifact does not report per-rule positive/acceptance counts (so for any rule whose Exp9825 certificate is null, decision agreement alone would not exercise non-empty threshold boundaries), and it elides 14 entries of `gate_check_summary` (so the exact Rust clippy/test gate command invocations are summarized via booleans rather than shown verbatim).

## WAS THAT CHECKED
Yes. Refutation was genuinely possible and checked in `current_work_receipts` (`rust_evaluation` executed `target/release/contrastive_energy_9829` on the Exp9825 `fitted_heads.json` and Exp9823 `static_train_cal_test_views.json`), `rows` and `parity_breakdown` (comparing all 4 heads across all 900 items in `TRAIN450`, `CAL150`, and `TEST300`, yielding `0.0` max diff against Python and non-zero 1–2 ULP diffs of `1.39e-16` to `4.44e-16` against Exp9825's independent sealed predictions, plus `1.0` agreement across `exp9817` and 10,800 decisions per selective rule family), `gate_check_summary` / top-level Rust checks (`owned_pytest`, `ruff`, `format`, `cargo_clippy_passed`, `cargo_test_passed`, `rust_json_float_roundtrip`, `rust_unsafe_blocks_count`, 100% owned statement coverage), and preconditions (`label_access_count: 0`, `verifier_is_oracle: false`, explicit disclaimer of efficacy or acceleration claims). Although per-rule acceptance counts are not reported (leaving possible vacuous agreement on null certificates unquantified), continuous float64 parity across all 4 heads and 900 items against both Python and sealed Exp9825 outputs directly falsifies implementation drift without relying on decision counts alone. Separate non-gating `health_run` checks (`historical_library_clippy` failure and `repository_health` timeout) are explicitly scoped out under `gate_policy: "current_milestone_only_v1"` and `affects_gate: false` and do not contradict v830 parity.

## EVIDENCE
- `"honest_verdict": "complete_positive_v830_qa_rust_parity"`
- `"verdict_class": "positive"`
- `"qa_rust_parity_ready_score": 1`
- `"verifier_is_oracle": false`
- `"label_access_count": 0`
- `"item_count": 900`
- `"name": "rust_evaluation"`, `"exit_code": 0`, `"passed": true`
- `"max_abs_prob_diff_all_heads": 0.0`
- `"all_rules_decision_agreement_rate": 1.0`
- `"sealed_max_abs_prob_diff": 3.885780586188048e-16`
- `"sealed_max_abs_prob_diff": 4.440892098500626e-16`
- `"sealed_max_abs_prob_diff": 1.3877787807814457e-16`
- `"max_abs_prob_diff": 3.3306690738754696e-16`
- `"decision_count": 10800`, `"agreement_rate": 1.0`
- `"rust_json_float_roundtrip": true`, `"rust_unsafe_blocks_count": 0`, `"cargo_clippy_passed": true`, `"cargo_test_passed": true`, `"percent_covered": 100.0`
- `"No label decoding, training, inference, efficacy or acceleration claim."`
- `"timing_scope": "single scoring batch; excludes JSON IO and process startup; descriptive only"`
- `"gate_policy": "current_milestone_only_v1"`, `"affects_gate": false`

## RECOMMENDATION
KEEP

## experiment_9830_v830_fever_gold_cohort_authority.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a dataset-cohort scaffolding, sealing, and preregistration receipt artifact making no comparative or empirical scientific claim; it loads no inference weights, generates zero tokens, evaluates no detector or baseline arm, and explicitly defers its preregistered hypothesis to a future evaluation. The only claim the artifact makes is operational cohort-authority readiness (that 900 FEVER items were deduplicated, filtered for exposure and token length, split into TRAIN450/CAL150/TEST300 shards, sealed before label access, and validated by owned code gates), which would be refuted by non-zero exposure or shingle overlap, insufficient eligible items, tokens exceeding `L_pad`, label access before sealing, or failing owned gates.

## WAS THAT CHECKED
No scientific or comparative evaluation was run (and none is claimed; the artifact lacks model inference outputs, arm metrics, or held-out test scores by design). The operational scaffolding invariants were checked in the artifact: exposure and shingle overlap (`source_id_overlap_count` = 0, `prose_shingle_overlap_count` = 0 across 33 files checked with 28 excluded for exposure), token budget (`max_total_tokens` = 305 within `L_pad` = 512, 0 token exclusions), split counts (`TRAIN450`: 450, `CAL150`: 150, `TEST300`: 300 from 1905 eligible candidates), seal ordering (`roles_sealed_before_label_access`: true, `evaluator_labels_unopened`: true), and owned test/lint/coverage gates (100.0% statement coverage; note that 7 of 10 `gate_check_summary` entries are elided, and the separate non-gating full-repo `health_run` timed out with `affects_gate`: false).

## EVIDENCE
- `"task_classification": "synthesis_only"`
- `"task_id": "exp9830-fever-gold-cohort-authority"`
- `"inference_substrate_class": "no_model_load"`
- `"MODEL_SPECS": []`
- `"generated_tokens": 0`
- `"inference_invoked": false`
- `"inference_weights_loaded": false`
- `"role": "gguf_tokenizer_metadata_only"`
- `"operation": "embedded_tokenizer_metadata_read"`
- `"vocab_only": true`
- `"methodology": "Authenticated FEVER test Arrow; source strata only for balance. CPU GGUF tokenizer metadata only; no inference weights or forward pass. Exact dual templates, L_pad512. Binary labels 0=SUPPORTS,1=REFUTES derived after authenticated public seal; evaluator vault exclusively written and never reopened or hashed afterward. No detector efficacy measured."`
- `"scientific_scores": "pre-registered only; no efficacy score measured by this authority"`
- `"target_certificate_claimed": false`
- `"fever_cohort_authority_ready_score": 1`
- `"honest_verdict": "complete_positive_v830_fever_gold_cohort_authority"`
- `"verdict_class": "positive"`
- `"verifier_is_oracle": false`
- `"source_id_overlap_count": 0`
- `"prose_shingle_overlap_count": 0`
- `"roles_sealed_before_label_access": true`
- `"evaluator_labels_unopened": true`
- `"item_count": 900`
- `"max_total_tokens": 305`
- `"percent_covered": 100.0`

## RECOMMENDATION
KEEP

## experiment_9831_v830_fever_logits_a.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a data-collection and receipt artifact for FEVER shard A that makes no comparative or efficacy claim (it lacks label evaluations, baselines, comparator arms, and scoring metrics by design). For its operational collection-integrity receipt alone, refutation would be any failed or missing forward passes (`forward_calls_failed > 0` or fewer than 612 completed forwards), any non-zero logit drift on the end-of-shard determinism repeats (`spot_check_max_abs_logit_error > 0.0` or any `spot_check_rows` entry with `passed: false`), any label leakage (`label_access_count > 0` or `label_files_unopened: false`), unexpected token generation (`generated_tokens > 0`), or incomplete items in `rows` / `per_unit_rows`.

## WAS THAT CHECKED
Not applicable for a comparative or efficacy claim, because no labels, baselines, or downstream evaluations are present in this shard-collection stage. For collection integrity, yes: forward counts and zero generation were checked in `current_work_receipts` and `gpu_telemetry`, label isolation was checked in `label_access_count` and `preconditions_checked`, and end-of-shard determinism was checked across 6 repeated items in `spot_check_rows` (indices 0, 50, 100, 150, 200, 250), all passing with `0.0` max absolute logit error. Note that 297 of 300 entries in `per_unit_rows`/`rows` and 7 of 10 entries in `gate_check_summary` are elided in this view, and the non-gating `health_run` job `repository_health` timed out (`affects_gate: false`), though neither indicates a comparative claim or collection failure.

## EVIDENCE
- `"methodology"`: `"Readiness describes collection integrity; no efficacy claim."`
- `"honest_verdict": "complete_positive_v830_fever_logits_a"`, `"verdict_class": "positive"`, `"fever_logits_a_ready_score": 1`
- `"label_access_count": 0`, `"label_files_unopened": true`, `"generated_tokens": 0`, `"inference_substrate_class": "model_load_no_generation"`
- `"item_count": 300`, `"forward_count": 600`, `"spot_check_forward_count": 12`, `"raw_pair_archive_count": 30`
- `"forward_calls_attempted": 612`, `"forward_calls_completed": 612`, `"forward_calls_failed": 0`
- `"spot_check_max_abs_logit_error": 0.0`, `"max_abs_logit_error": 0.0`, `"passed": true`
- `"absolute_metric": 1.0`, `"status": "completed"`
- `"affects_gate": false`, `"name": "repository_health"`, `"passed": false`, `"timed_out": true`

## RECOMMENDATION
KEEP

## experiment_9832_v830_fever_logits_b.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a blind logit-collection and determinism receipt artifact for FEVER shard B, not an efficacy or comparative experiment; it opens no labels, trains no model, runs no comparator or baseline, and explicitly disclaims any efficacy claim. For the underlying operational collection-readiness assertion (that all 300 items completed deterministic dual-pass logit extraction cleanly), refutation would be: any failed or incomplete forward call, non-zero logit error on the six end-of-shard repeats, non-null measurement error, unauthorized label access or token generation, failed owned validation gates, or failed/incomplete entries among the 297 elided `rows`/`per_unit_rows` entries or elided `gate_check_summary` entries. (Because the artifact lacks ground-truth labels, baselines, and task metrics, downstream aggregation should not treat `verdict_class` or `honest_verdict` as a comparative performance claim.)

## WAS THAT CHECKED
No comparative or efficacy claim was tested because none is made (labels are unopened and no baselines or evaluation metrics exist). Operational collection integrity and runtime determinism were checked and passed in the artifact: `current_work_receipts` records 612/612 completed forward calls with 0 failures and 0 generated tokens; `label_access_count` is 0 with `label_files_unopened` true; `measurement_error` is null; and all six end-of-shard determinism repeats in `spot_check_rows` (selection orders 0, 50, 100, 150, 200, 250) passed with 0.0 max absolute logit error. Note that 297 of 300 rows in `rows`/`per_unit_rows`, 7 of 10 entries in `gate_check_summary`, and the external referenced output files (`features.json`, `raw-pairs.json`, `work.json`, `runtime.json`) are not inlined here, and the non-gating `health_run` check `repository_health` timed out (`exit_code` -9) with `affects_gate` set to false under `current_milestone_only_v1`.

## EVIDENCE
- `methodology`: `"Live frozen GPU1 Qwen3.8-27B full-vocabulary dual-pass logits; literal sealed conditional Evidence/Claim and unconditional Claim templates; right pad512, memory_clear before every forward, zero generation and label access; exact Exp9830 preregistered float64 vectors; every tenth item archived; six end-of-shard repeats. Readiness describes collection integrity; no efficacy claim."`
- `honest_verdict`: `"complete_positive_v830_fever_logits_b"`, `verdict_class`: `"positive"`, `fever_logits_b_ready_score`: `1`
- `label_access_count`: `0`, `label_files_unopened`: `true`, `generated_tokens`: `0`, `inference_substrate_class`: `"model_load_no_generation"`, `small_ebm_training` with `"performed": false`
- `item_count`: `300`, `forward_count`: `600`, `spot_check_forward_count`: `12`, `raw_pair_archive_count`: `30`, `measurement_error`: `null`
- `forward_calls_attempted`: `612`, `forward_calls_completed`: `612`, `forward_calls_failed`: `0`, `model_loads_completed`: `1`
- `spot_check_max_abs_logit_error`: `0.0`, and all six entries in `spot_check_rows` report `"max_abs_logit_error": 0.0` and `"passed": true`
- Visible entries in `per_unit_rows` and `rows` record `"status": "completed"` and `"absolute_metric": 1.0`
- Output receipts: `shard_feature_table_reference`, `raw_pair_manifest_reference`, `work_reference`, `runtime_reference`
- Non-gating `health_run`: `"affects_gate": false`, `"gate_policy": "current_milestone_only_v1"`, `"repository_health"`, `"timed_out": true`, `"exit_code": -9`

## RECOMMENDATION
KEEP

## experiment_9833_v830_fever_logits_c.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a data-collection and shard-readiness receipt artifact making no comparative or efficacy claim (it collects dual-pass logits for FEVER shard C with zero label access and explicitly disclaims any efficacy claim). It lacks labels, evaluation metrics, and comparator/rival arms because no method comparison is being performed. What would refute its operational readiness receipt itself is any collection-integrity failure: incomplete items or failed forward calls (`forward_calls_failed > 0`), non-zero determinism drift on the six end-of-shard repeats (`spot_check_max_abs_logit_error > 0.0`), opened label files or non-zero `label_access_count`, missing exclusive GPU lease, or a failing milestone gate.

## WAS THAT CHECKED
No comparative or efficacy evaluation was checked, because none is claimed (and labels were never accessed). The operational collection-integrity checks underlying readiness were checked and passed in the artifact: `current_work_receipts` records 612/612 completed forward calls with 0 failures and 0 generated tokens; `spot_check_rows` checks six end-of-shard repeat items (`selection_order` 0, 50, 100, 150, 200, 250) with 0.0 max absolute logit error; `preconditions_checked` verifies `exclusive_gpu_lease` and `label_files_unopened`; `gate_check_summary` shows `owned_pytest`, `ruff`, and `format` passing (7 additional gate entries and 297 of 300 `rows` are elided in the excerpt). Separately, `health_run` shows `repository_health` timed out (`exit_code` `-9`), which is explicitly marked `affects_gate: false` under `current_milestone_only_v1`.

## EVIDENCE
- `methodology`: `"Live frozen GPU1 Qwen3.8-27B full-vocabulary dual-pass logits; literal sealed conditional Evidence/Claim and unconditional Claim templates; right pad512, memory_clear before every forward, zero generation and label access; exact Exp9830 preregistered float64 vectors; every tenth item archived; six end-of-shard repeats. Readiness describes collection integrity; no efficacy claim."`
- `honest_verdict`: `"complete_positive_v830_fever_logits_c"`
- `verdict_class`: `"positive"`
- `fever_logits_c_ready_score`: `1`
- `label_access_count`: `0`
- `label_files_unopened`: `true`
- `generated_tokens`: `0`
- `small_ebm_training` / `performed`: `false`
- `item_count`: `300`
- `forward_count`: `600`
- `raw_pair_archive_count`: `30`
- `forward_calls_attempted`: `612`, `forward_calls_completed`: `612`, `forward_calls_failed`: `0`
- `spot_check_forward_count`: `12`, `spot_check_max_abs_logit_error`: `0.0`
- `health_run` / `affects_gate`: `false`, `name`: `"repository_health"`, `passed`: `false`, `timed_out`: `true`, `exit_code`: `-9`

## RECOMMENDATION
KEEP

## experiment_9834_v830_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a synthesis-only administrative reconciliation receipt making no comparative or scientific efficacy claim. Its procedural reconciliation status would be refuted if any of the twelve upstream slots were missing or failed hash authentication, if any upstream scientific null were rewritten or promoted into a scientific win, or if owned-code validation gates failed. It would also become overstated if downstream consumers treated its administrative positive verdict token as scientific validation, or if the excluded repo-wide test timeouts (`historical_e2e` and `repository_health`, both exited `-9` with `timed_out: true`) were required by the gate rather than excluded via `affects_gate: false`. Note that 10 of 13 `outcome_rows` and 7 of 10 `gate_check_summary` entries are elided in the provided JSON, so complete row-by-row inspection of those elided entries is absent from this view.

## WAS THAT CHECKED
Yes for administrative reconciliation preconditions and owned-code gates, and not applicable for scientific efficacy because no model or comparative arm was run. Input authentication and slot completeness are checked in `preconditions_checked` and `current_work_receipts`; owned-code tests, linting, importer isolation, and 100% statement coverage are checked in `gate_check_summary` and `owned_statement_coverage`; upstream scientific nulls (`qa_science_outcome`, `shifted_learning`, `victris_v31`) are explicitly preserved as `null` in `continuation_decisions` and their respective summary blocks (all flagged `current_measurement: false`); and historical publication gates are recorded separately in `publication_gate_snapshot` while `current_science_paper_ready` remains `false`. Repo-wide `health_run` checks (`historical_e2e` and `repository_health`) were executed and failed via timeout, but were explicitly excluded from gating (`affects_gate: false`, `gate_policy: "current_milestone_only_v1"`). No comparative baselines, model inference, or held-out evaluations were run (`MODEL_SPECS` is empty, `forward_calls: 0`, `effective_independent_groups: 0`).

## EVIDENCE
- `"claim_scope": "Administrative reconciliation only; upstream nulls, blocks and missing measurements remain unchanged."`
- `"task_classification": "synthesis_only"`
- `"honest_verdict": "complete_positive_v830_reconciliation"`
- `"verdict_class": "positive"`
- `"reconciliation_ready_score": 1`
- `"MODEL_SPECS": []`
- `"inference_substrate_class": "no_model_load"`
- `"target_model": "not_applicable_no_model_load"`
- `"operation": "authenticate_and_reconcile_twelve_upstream_slots"`
- `"forward_calls": 0`, `"generated_tokens": 0`, `"model_loads": 0`
- `"effective_independent_groups": 0`, `"unit": "administrative outcome slots"`
- `"current_science_paper_ready": false`
- `"independent_generalization_score": null`
- `"authenticated_inputs": true`, `"missing_upstream_slots": []`
- `"gate_policy": "current_milestone_only_v1"`, `"gate_scope": "current_owned_code_only"`
- `"current_measurement": false`
- `"disposition": "null"`
- `"scientific_success_inferred": false`, `"retry_honest_null_as_win": false`
- `"affects_gate": false`, `"timed_out": true`, `"exit_code": -9`

## RECOMMENDATION
KEEP
