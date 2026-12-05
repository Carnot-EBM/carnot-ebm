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
| CANNOT_DETERMINE | 1 |

## experiment_9840_v831_fever_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
The V831 FEVER decision audit completed (`fever_audit_complete_score = 1`) and produced a complete null result with zero independent generalization (`honest_verdict = "complete_null_v831_fever_decision_audit"`, `independent_generalization_score = 0`).

## WHAT WOULD REFUTE IT
Either of the following observations in the gate-affecting primary TEST300 tables would refute or invalidate the complete-null claim: (1) a treatment arm (such as `localized_contrastive_energy`, `combined_rich`, or an online adaptive arm) statistically beating the cheapest serious baselines (`probability_length_rich`, `adaptive_probability_length_rich`, and `prevalence`) on the primary TEST300 discrimination, calibration, or selective-acceptance gate criteria, which would directly contradict `complete_null_v831_fever_decision_audit` and `independent_generalization_score = 0`; or (2) a primary decision gate constructed so that a positive outcome could not occur (for example, an unachievable threshold grid that aborts at `0.01` with zero accepted items, as seen in the descriptive `fst_cp_test300_summary`), or row-validity exclusions/wrong-key reads causing an artificial null. For `fever_audit_complete_score = 1`, failure of any required milestone gate check would refute completeness.

## WAS THAT CHECKED
No — it cannot be verified from the provided artifact text because the JSON is hard-truncated mid-object inside `length_tertile_slices.medium.online_arm_metrics.adaptive_kan_tsl_1d_legacy` (ending at `"brier": 0.307212`), omitting all top-level keys alphabetically after `length_tertile_slices`. Every analysis block visible before truncation is explicitly marked `"affects_gate": false` and `"descriptive_only": true` (`crc_feasibility_phase_2606_29054`, `cross_dataset_transfer_summary`, `fst_cp_test300_summary`, and `length_tertile_slices`), all four visible contrasts in `cross_dataset_transfer_summary` have `"fair_primary": false`, and `gate_check_summary` has 8 of its entries elided. Because the artifact lacks the gate-affecting (`affects_gate: true`) primary TEST300 arm metrics, primary paired contrasts (`fair_primary: true`) against `probability_length_rich` and `prevalence`, the exact scoring/verdict rules for `honest_verdict` and `independent_generalization_score`, and any row-validity flags, it is impossible to check whether refutation was genuinely possible or whether the primary rows support or contradict the null. In the visible descriptive fragments, `localized_contrastive_energy` strongly outperforms frozen transfers on TEST300 AUROC and Brier, and both `combined_rich` and `localized_contrastive_energy` exceed `probability_length_rich` on AUROC and Brier in the `long` length tertile while accepting 0–1 items; without the truncated primary TEST300 tables and gate definition, we cannot determine whether the null reflects a genuine failure on the primary gate or a contradiction/degenerate threshold gate.

## EVIDENCE
- Headline verdict and scores: `"honest_verdict": "complete_null_v831_fever_decision_audit"`, `"independent_generalization_score": 0`, `"fever_audit_complete_score": 1`, `"gate_policy": "current_milestone_only_v1"`.
- Every visible evaluation section is non-gating and descriptive: `crc_feasibility_phase_2606_29054`, `cross_dataset_transfer_summary`, `fst_cp_test300_summary`, and `length_tertile_slices` each carry `"affects_gate": false` and `"descriptive_only": true`; `health_run` carries `"affects_gate": false` with `"repository_health"` under `"failed"` and `"timeouts"`.
- Visible contrasts are non-primary: every contrast in `cross_dataset_transfer_summary` carries `"fair_primary": false`; in those contrasts, `"treatment": "frozen_qa_localized_transfer"` vs `"control": "localized_contrastive_energy"` has `"direction": "positive favors treatment"`, `"point": -0.13168888888888897` (AUROC) and `"point": -0.2922668125898403` (Brier).
- Visible `fst_cp_test300_summary` carries `"cal150_touched_before_cert": true`, and all 12 arms across `"0.1"`, `"0.2"`, `"0.4"` show `"stopped_at": 0.01`, `"accepted_count": 0`, `"upper_risk": null`, `"sealed_threshold": null`, and `"finite_sample_certificate_holds": false`.
- Visible `length_tertile_slices` `"long"` static arm metrics (`"sample_size": 100`, `"error_count": 52`) show `combined_rich` (`"auroc": 0.7668269230769231`, `"brier": 0.19569867570463603`, `"accepted_count": 1`), `localized_contrastive_energy` (`"auroc": 0.7347756410256411`, `"brier": 0.2104672593966015`, `"accepted_count": 0`), and `probability_length_rich` (`"auroc": 0.6670673076923077`, `"brier": 0.22890576446510683`, `"accepted_count": 0`).
- Elisions and terminal truncation in the artifact text: `"... 17 more entries elided ..."` (in `crc_feasibility_phase_2606_29054`), `"... 8 more entries elided ..."` (in `gate_check_summary`), and final line `"brier": 0.307212` inside `length_tertile_slices` `"medium"` `adaptive_kan_tsl_1d_legacy`.

## RECOMMENDATION
KEEP

## experiment_9841_v831_fever_complete_cost.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
Three fresh sequential live-GPU processes running Qwen3.8-27B-GGUF on 100 sealed FEVER Gold TEST300 items achieve exact native probability and decision parity with Exp9838 and zero cross-process drift, with complete end-to-end service and durable-adaptation cost accounting showing the frozen LLM dominates warm uncached wall time while heads and causal guards add negligible overhead and no interference.

## WHAT WOULD REFUTE IT
Any of the following observations in the artifact's own data would refute the headline claim:
1. Cross-process nondeterminism or native divergence from Exp9838 (`max_cross_process_drift > 0`, `max_cross_process_prob_diff > 0`, `exact_expected_match_rate < 1.0`, `native_head_parity_rate < 1.0`, or `native_decision_parity_rate < 1.0`).
2. Failed, cancelled, or mocked live GPU invocations (`model_invoked: false`, `forward_calls_failed > 0`, or fewer than 600 completed forwards across 3 fresh processes).
3. Non-negligible head or guard overhead invalidating the bottleneck decomposition, double-counted or inconsistent clock sums, guard interference with durable 6-arm learning (`noninterference: false`), failed checkpoint readback (`readback_exact: false`), or leakage of TEST labels (`test_label_access_count > 0`).
4. Note also two minor checks not shown in full: individual per-item probability comparison rows are stored externally rather than inlined, and blocks 3-14 of the guard traces are elided (blocks 0-2 show zero accepted support on `pricecheck`, `safer`, `eprocess`, and `replay`, so non-empty-path guard runtime is not separately stress-tested). Neither is required by the scoped parity-and-measured-cost claim.

## WAS THAT CHECKED
Yes, directly in this artifact across all five review dimensions:
1. **Could it have failed?** Yes. Live GPU execution (`flash_attn: true`, `pad_length: 512`) was run across three separate OS processes (600 forwards, 9,600 probability comparisons) and checked for cross-process drift and Exp9838 parity; adaptation was checked for `noninterference`, `readback_exact`, and exact clock accounting across 15 blocks (90 updates). None of the failure modes occurred.
2. **Who is the oracle?** `verifier_is_oracle` is `false`, and the artifact explicitly disclaims any TEST efficacy or local external-hardware speedup claim (`claim_scope` and `local_speedup_claim: false`).
3. **What did the model see?** Checked via `test_label_access_count: 0` at both top level and in `adaptation_guard_overhead`; TEST300 items were only scored by frozen heads for parity and timing, while adaptation used released `TRAIN450`/`CAL150`.
4. **What would a real rival do?** Not a strawman-baseline claim; the comparisons are live native execution against Exp9838 and across fresh processes, plus measured component-cost decomposition (`warm_uncached` vs `cached_head_only`, `frozen_LLM` vs `statistics_and_heads` vs `guards`).
5. **Which rows count?** All 3 processes completed 200/200 forwards (`n: 300` each for `warm_uncached` and `cached_head_only`), all 90 adaptation updates completed with exact component clock sums, and all current-milestone gates passed. `health_run` did fail (`historical_fever_e2e` failed an import-isolation check because `fever_complete_cost_9841.py` imports Exp9838's reporting module, and `repository_health` timed out), but this is transparently reported with `affects_gate: false` under `gate_policy: "current_milestone_only_v1"` and does not contradict the parity or cost measurements.

## EVIDENCE
- `honest_verdict`: `"complete_positive_v831_fever_complete_cost"`, `verdict_class`: `"positive"`, `verifier_is_oracle`: `false`
- `claim_scope`: `"Native probability parity and measured service cost; no TEST efficacy or local external-hardware acceleration claim."`
- Parity and determinism: `exact_expected_match_rate`: `1.0`, `native_head_parity_rate`: `1.0`, `native_decision_parity_rate`: `1.0`, `max_cross_process_drift`: `0.0`, `max_cross_process_prob_diff`: `0.0`, `sample_size_budget` with `completed_forwards`: `600`, `fresh_processes`: `3`, `independent_questions`: `100`, `probability_comparisons`: `9600`
- Live multi-process execution: `current_work_receipts` for `"process-0"`, `"process-1"`, `"process-2"` each showing `model_invoked`: `true`, `model_loads_completed`: `1`, `forward_calls_completed`: `200`, `forward_calls_failed`: `0`, `generated_tokens`: `0`; `cold_model_load_timings_s`: `[7.395919527858496, 7.511567403096706, 7.361810390138999]`
- Service cost and Amdahl breakdown: `rows` with `boundary`: `"warm_uncached"` (`n`: `300`, `mean_wall_time_s`: `1.2718269197762486`, `wall_time_s`: `381.5480759328746`) and `boundary`: `"cached_head_only"` (`n`: `300`, `mean_wall_time_s`: `0.0016461780418731136`, `wall_time_s`: `0.4938534125619341`); `amdahl_ceiling_summary` for `"frozen_LLM"` (`measured_fraction`: `0.9230556803566754`, `amdahl_ceiling`: `12.996410971407638`, `local_speedup_claim`: `false`), `"statistics_and_heads"` (`measured_fraction`: `0.031120944281970396`, `amdahl_ceiling`: `1.0321205666468938`, `local_speedup_claim`: `false`), and `"guards"` (`measured_fraction`: `0.00012396582759421714`, `amdahl_ceiling`: `1.000123981197026`, `adaptation_bundle_ceiling`: `1.011335199649482`, `local_speedup_claim`: `false`)
- Adaptation and guard accounting: `adaptation_guard_overhead` with `completed_blocks`: `15`, `updates`: `90`, `complete_clock_s`: `9.456434974`, `durable_six_arm_learning`: `9.333134811`, `guard_bundle`: `0.10598917`, `released_CAL_and_designs`: `0.017310993`, `individual_paper_cost_s`: `null`, `noninterference`: `true`, `readback_exact`: `true`, `test_label_access_count`: `0`
- Non-gating repo health status: `health_run` with `affects_gate`: `false`, `gate_policy`: `"current_milestone_only_v1"`, `failed`: `["historical_fever_e2e", "repository_health"]`, `timeouts`: `["repository_health"]`

## RECOMMENDATION
KEEP

## experiment_9842_v831_fever_rust_parity.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
The standalone Rust binary (`contrastive_energy_9842`) achieves float64 numerical and selective-decision parity with the Python reference implementation and sealed upstream predictions from experiment 9838 across all 12 frozen FEVER heads and 900 items without loading a model or opening `TEST300` labels.

## WHAT WOULD REFUTE IT
Any of the following observations in the artifact's own data would refute the parity claim:
- A non-zero or above-ULP probability discrepancy (`max_abs_prob_diff_all_heads > 0` or `sealed_max_abs_prob_diff` materially exceeding float64 rounding precision) on any of the 12 heads or splits (`TRAIN450`, `CAL150`, `TEST300`).
- Any decision disagreement (`all_rules_decision_agreement_rate < 1.0` or any per-head/per-rule `agreement_rate < 1.0`) between the Rust and Python implementations.
- Execution, roundtrip, or gate failure of the Rust binary (`rust_evaluation` non-zero `exit_code`, `rust_json_float_roundtrip: false`, `cargo_test_passed: false`, `cargo_clippy_passed: false`, or `rust_unsafe_blocks_count > 0`).
- Evidence that `TEST300` labels were opened (`label_access_count > 0`) or that parity was achieved trivially by copying sealed outputs rather than recomputing them.
- On the decision-agreement sub-claim specifically, if all or nearly all selective-rule threshold certificates were null (since `"Null threshold certificates accept nothing"`), agreement on those cells would reduce to both sides rejecting every item; the artifact lacks per-rule acceptance counts or non-null certificate counts to show how often decision thresholds were actively crossed.

## WAS THAT CHECKED
Yes, for numerical parity, full-split execution, and owned-milestone gates, with one minor reporting gap on decision-boundary activity:
- Independent execution and numerical parity were checked in `current_work_receipts` (`rust_evaluation` ran the compiled release binary `contrastive_energy_9842` on `fitted_heads.json` and `static_train_cal_test_views.json`) and in `parity_breakdown` across all 12 heads and all 900 items (`TRAIN450`: 450, `CAL150`: 150, `TEST300`: 300). Live Rust-vs-Python differences are `0.0` everywhere, while differences against sealed upstream predictions from experiment 9838 are `0.0` on 1 head and `2.220446049250313e-16` to `3.3306690738754696e-16` (1–1.5 float64 ULPs) on 11 heads—showing genuine independent float64 recomputation rather than verbatim copying.
- Decision agreement was checked in `parity_breakdown` across all 12 heads for `exp9817` and 5 selective rule families at alphas `0.1`, `0.2`, and `0.4` (`32400` decisions per selective family, all `1.0`). However, the artifact does not report positive/accept decision counts or how many threshold certificates were non-null vs null, so it is not directly visible from the JSON alone how many selective-rule cells exercised non-trivial threshold comparisons (though continuous probability parity across all 10,800 head-item pairs is still fully falsifiable and checked).
- Build, safety, coverage, and label-hygiene preconditions were checked via `cargo_clippy_passed`, `cargo_test_passed`, `rust_json_float_roundtrip`, `rust_unsafe_blocks_count`, `owned_statement_coverage`, `gate_check_summary`, `label_access_count`, and `preconditions_checked`. Note that `health_run` reports failures on `historical_library_clippy` and a timeout on `repository_health`, which are explicitly scoped out of the parity gate (`gate_policy: "current_milestone_only_v1"`, `affects_gate: false`) and do not contradict parity of `contrastive_energy_9842`.
- No efficacy, generalization, or acceleration claim is made (`methodology` explicitly disclaims them, and `observed_speedup_ratio` is marked `"descriptive only"`), so neither in-sample leakage nor baseline-beating flaws apply.

## EVIDENCE
- `honest_verdict`: `"complete_positive_v831_fever_rust_parity"`, `verdict_class`: `"positive"`, `fever_rust_parity_ready_score`: `1`, `task_classification`: `"synthesis_only"`
- `methodology`: `"Deterministic CPU synthesis; frozen float64 head scoring and seal replay only. No label decoding, training, inference, efficacy or acceleration claim. Near-zero probability differences and full decision agreement are expected parity outcomes. Null threshold certificates accept nothing."`
- `operation`: `"f64_head_scoring_parity"`, `name`: `"rust_evaluation"`, `exit_code`: `0`, `passed`: `true`, `wall_time_s`: `0.06444377591833472`
- `item_count`: `900`, `heads`: `12`, `max_abs_prob_diff_all_heads`: `0.0`, `all_rules_decision_agreement_rate`: `1.0`
- `sealed_test300`: `item_count`: `300`, `max_abs_prob_diff`: `3.3306690738754696e-16`; per-head `sealed_max_abs_prob_diff` values of `0.0`, `2.220446049250313e-16`, and `3.3306690738754696e-16` across all 12 heads
- `decision_count`: `32400` with `agreement_rate`: `1.0` for `fst_cp`, `pac_betting`, `safer_clopper_pearson`, `score_evalue`, and `scrc`
- `cargo_clippy_passed`: `true`, `cargo_test_passed`: `true`, `rust_json_float_roundtrip`: `true`, `rust_unsafe_blocks_count`: `0`, `percent_covered`: `100.0`
- `label_access_count`: `0`, `model_loaded`: `false`, `preconditions_checked`: `"TEST300_labels_unopened"`, `"no_model_load"`
- `timing_scope`: `"single scoring batch; excludes JSON IO and process startup; descriptive only"`
- `gate_policy`: `"current_milestone_only_v1"`, `health_run` `affects_gate`: `false`

## RECOMMENDATION
KEEP

## experiment_9843_v831_prmbench_cohort_authority.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
There is no comparative or efficacy claim to refute in this artifact: it is a cohort-construction, tokenization, sealing, and preregistration receipt that explicitly disqualifies itself from scientific efficacy scoring and makes no certificate or performance claim. Its receipt-level status would only be contradicted if it secretly claimed an efficacy verdict, showed non-zero overlap leakage, or accessed evaluator labels before sealing roles. The preregistered `primary_hypothesis` (that `localized_contrastive_energy` improves `TEST200` AUROC and Brier beyond `probability_length_rich`) is not tested here and would only be refuted in a downstream inference run where paired bootstrap lower bounds are <= 0 or energy accepted-risk exceeds control accepted-risk.

## WAS THAT CHECKED
No comparative scientific evaluation was checked in this artifact, because no model weights were loaded, no inference was run, and no scores were computed; the artifact lacks any fitted heads, evaluation metrics, or arm comparisons by design. Receipt-level cohort checks were recorded in the artifact (tokenization filtering to 600 items across `TRAIN300`/`CAL100`/`TEST200`, `source_id_overlap_count` and `prose_shingle_overlap_count` of 0, `roles_sealed_before_label_access` true, `evaluator_labels_unopened` true, and passing owned test/lint gates, though 7 entries of `gate_check_summary` are elided and the non-gating `health` test run timed out).

## EVIDENCE
- `honest_verdict`: `"complete_disqualified_v831_prmbench_cohort_authority"`
- `verdict_class`: `"disqualified"`
- `task_classification`: `"synthesis_only"`
- `inference_substrate`: `"no_model_load_v831_prmbench_authority"`
- `inference_substrate_class`: `"no_model_load"`
- `scientific_scores`: `"pre-registered only; no efficacy score measured by this authority"`
- `prmbench_cohort_authority_ready_score`: `0`
- `MODEL_SPECS`: `[]`
- `generated_tokens`: `0`
- `inference_invoked`: `false`
- `inference_weights_loaded`: `false`
- `role`: `"gguf_tokenizer_metadata_only"`
- `evaluator_labels_unopened`: `true`
- `roles_sealed_before_label_access`: `true`
- `target_certificate_claimed`: `false`
- `certificate_claimed`: `false`
- `verifier_is_oracle`: `false`

## RECOMMENDATION
KEEP

## experiment_9844_prmbench_logits_a.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a pre-execution orchestration receipt (`blocked_gate_check_v1`) recording that the experiment was blocked before running, not an experimental or comparative claim; there is no method, oracle, generalization, or baseline claim to refute. The operational receipt itself would only be contradicted if every entry in `gates_evaluated` had `passed: true` or if `exp9843-prmbench-cohort-authority.prmbench_cohort_authority_ready_score` had actually equaled `1` (the upstream artifact itself is referenced by path and sha256 rather than embedded here).

## WAS THAT CHECKED
Yes, at the gate-receipt level: `gates_evaluated` lists both precondition checks and explicitly logs `passed: true` for `exp9835-contract` (`actual: 1`, `expected: 1`) and `passed: false` for `exp9843-prmbench-cohort-authority` (`actual: 0`, `expected: 1`), consistent with `blocked_diagnostic_contract`, `gate_check_summary`, `status`, and `honest_verdict`. No model runs, logits, metrics, or comparator arms were evaluated because execution stopped at `conductor_pre_gate` (`duration_s: 0.0`).

## EVIDENCE
- `"schema": "blocked_gate_check_v1"`
- `"status": "blocked"`
- `"duration_s": 0.0`
- `"honest_verdict": "blocked_gate_check_failed"`
- `"blocked_at_layer": "conductor_pre_gate"`
- `"gate_check_summary": "gate-unsat(final): 1 of 2 gate(s) failed; first failure: exp9843-prmbench-cohort-authority.prmbench_cohort_authority_ready_score (actual=0 == expected=1)"`
- `"artifact_field": "prmbench_cohort_authority_ready_score"`
- `"expected": 1`
- `"actual": 0`
- `"passed": false`

## RECOMMENDATION
KEEP

## experiment_9845_prmbench_logits_b.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a pre-gate receipt recording that execution was blocked before running; it makes no experimental, methodological, or comparative claim. The only factual assertion present—that an upstream gate check failed and blocked execution—would be refuted if all entries in `gates_evaluated` had passed (`actual` matching `expected` with `passed: true`) or if the upstream artifact referenced by `failed_evidence_path` actually held `prmbench_cohort_authority_ready_score` equal to `1` rather than `0`.

## WAS THAT CHECKED
Yes, at the gate-receipt level: `gates_evaluated` records both evaluated gates, their operators, expected and observed values/types, pass/fail outcomes, and SHA-256 hashes of the upstream artifacts, and the top-level fields and `blocked_diagnostic_contract` agree with the failed second gate. No experimental evaluation occurred because execution halted at `conductor_pre_gate` (`duration_s` is `0.0`), and the upstream JSON file itself is not embedded here to independently re-verify its contents.

## EVIDENCE
- `"schema": "blocked_gate_check_v1"`
- `"status": "blocked"`
- `"duration_s": 0.0`
- `"honest_verdict": "blocked_gate_check_failed"`
- `"blocked_at_layer": "conductor_pre_gate"`
- `"gate_check_summary": "gate-unsat(final): 1 of 2 gate(s) failed; first failure: exp9843-prmbench-cohort-authority.prmbench_cohort_authority_ready_score (actual=0 == expected=1)"`
- `"upstream": "exp9835-contract"` with `"passed": true`
- `"upstream": "exp9843-prmbench-cohort-authority"`, `"artifact_field": "prmbench_cohort_authority_ready_score"`, `"expected": 1`, `"actual": 0`, `"passed": false`

## RECOMMENDATION
KEEP

## experiment_9846_prmbench_logits_c.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a pre-execution gate-check receipt rather than an experimental or comparative result; no claim about the intended experiment (collecting Qwen3.8-27B logits for PRMBench_Preview Shard C) is made because the experiment did not run. The only observation in this artifact's own data that would refute its blocked-status receipt would be all entries in `gates_evaluated` having `passed` set to `true`, or a mismatch between the reported failure fields (`failed_upstream`, `failed_field`, `failed_expected`, `failed_observed`) and the corresponding entry in `gates_evaluated`.

## WAS THAT CHECKED
Yes, within the receipt itself: `gates_evaluated` logs both precondition gates (`exp9835-contract` passing with `1 == 1` and `exp9843-prmbench-cohort-authority` failing with `0 == 1`), which matches `gate_check_summary`, `blocked_diagnostic_contract`, and the top-level `failed_*` fields. No model outputs, logits, or comparative baselines were evaluated because execution halted at `conductor_pre_gate` with `duration_s` equal to `0.0`.

## EVIDENCE
- `schema`: `blocked_gate_check_v1`
- `status`: `blocked`
- `honest_verdict`: `blocked_gate_check_failed`
- `duration_s`: `0.0`
- `blocked_at_layer`: `conductor_pre_gate`
- `gate_check_summary`: `gate-unsat(final): 1 of 2 gate(s) failed; first failure: exp9843-prmbench-cohort-authority.prmbench_cohort_authority_ready_score (actual=0 == expected=1)`
- `failed_upstream`: `exp9843-prmbench-cohort-authority`
- `failed_field`: `prmbench_cohort_authority_ready_score`
- `failed_expected`: `1`
- `failed_observed`: `0`
- `gates_evaluated` contains `exp9835-contract` with `actual`: `1`, `expected`: `1`, `passed`: `true` and `exp9843-prmbench-cohort-authority` with `actual`: `0`, `expected`: `1`, `passed`: `false`

## RECOMMENDATION
KEEP

## experiment_9847_v831_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a synthesis/reconciliation receipt artifact rather than a comparative or scientific experiment, so it makes no scientific or comparative claim to refute. Treated strictly as an administrative reconciliation receipt, it would be contradicted by missing or unauthenticated upstream slot artifacts, failing current-milestone gate checks (owned tests, lint, preexisting importers, or coverage), importing historical Python producers, unmet historical G1-G4 publication gates, or silently upgrading any upstream null, disqualified, or blocked result into a scientific win. It lacks any model evaluation, comparator arm, or held-out scientific measurement, none of which it claims.

## WAS THAT CHECKED
Yes for the administrative reconciliation scope: the artifact checks and records upstream slot authentication, zero missing slots, no historical Python imports, owned tests, preexisting importer count, ruff, 100% owned statement coverage, and live execution of `scripts/publication_gate.py --json` for historical G1-G4, while explicitly preserving every upstream null (`fever_science_summary`, `shifted_learning_summary`, `victris_summary`), disqualification (`prmbench_cohort_and_shards_summary`), and block (shards 9844-9846) with `current_science_paper_ready` kept false. Two non-gating health checks (`historical_e2e` and `repository_health`) were run and timed out, transparently recorded under `health_run` with `affects_gate` set to false under `current_milestone_only_v1`. No comparative or scientific test was run, matching the artifact's stated administrative-only scope (10 of 13 outcome rows and 7 of 10 gate checks are elided in the provided excerpt, though all domain summaries and preconditions are present).

## EVIDENCE
- `task_classification`: `"synthesis_only"`
- `claim_scope`: `"Administrative reconciliation only; upstream nulls, blocks and missing measurements remain unchanged."`
- `honest_verdict`: `"complete_positive_v831_reconciliation"`
- `inference_substrate_class`: `"no_model_load"`, `target_model`: `"not_applicable_no_model_load"`, `MODEL_SPECS`: `[]`
- `operation`: `"authenticate_and_reconcile_twelve_upstream_slots"`, `forward_calls`: `0`, `generated_tokens`: `0`, `model_loads`: `0`
- `unit`: `"administrative outcome slots"`, `effective_independent_groups`: `0`
- `current_science_paper_ready`: `false`, `independent_generalization_score`: `null`, `scientific_success_inferred`: `false`, `current_measurement`: `false`, `retry_honest_null_as_win`: `false`
- `authenticated_inputs`: `true`, `missing_upstream_slots`: `[]`, `historical_python_imported`: `false`, `inference_required`: `false`, `unmet_gates`: `[]`
- `disposition`: `"null"`, `"disqualified"`, `"blocked"`, `"passed"`
- `health_run`: `affects_gate`: `false`, `timed_out`: `true`, `gate_policy`: `"current_milestone_only_v1"`

## RECOMMENDATION
KEEP
