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
| NO_CLAIM | 6 |

## experiment_9760_v825_contract.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is an infrastructure scaffolding and execution-contract qualification receipt artifact making no scientific, model-performance, or comparative claim (there are no models, datasets, or comparator arms to evaluate). Treated strictly as a contract-readiness receipt under the current-milestone-only gate policy, its readiness status would be refuted if any of the 8 required gating checks (`owned_tests`, `zero_preexisting_importers`, `ruff_check`, `ruff_format`, `mypy`, `spec_coverage`, `owned_coverage`, `cold_replay`) failed or timed out, if owned statement coverage fell below 100%, if forbidden shared-module changes occurred, or if the observed contract task specification failed to match expected entries in `per_unit_rows` (whose tail is truncated in this excerpt).

## WAS THAT CHECKED
Yes, for the contract qualification receipt: all 8 required checks in `gate_check_summary` ran and exited cleanly with exit code 0 and `passed: true` across `gating_checks` and `current_work_receipts`, `owned_statement_coverage` recorded 100.0% across all 3 owned files with zero preexisting importers, and `gate_policy` and `forbidden_shared_module_changes` passed in `per_unit_rows`. The non-gating `health_run` (`affects_gate: false`) hit 2 failures (`historical_v816`, `direct_consumers_v790_victris`), 41 timeouts, and 20 unrun suites under its 600s cap (only `direct_consumers_v788_victris` passed), which is explicitly excluded from gating by `gate_policy: current_milestone_only_v1` and `field_principles.readiness: current_milestone_only`. Entries in `per_unit_rows` past the truncation point inside `complete_ordered_contract` are not visible in the excerpt, and no empirical or baseline comparison is present because no comparative claim is made.

## EVIDENCE
- `methodology_note`: `"Deterministic authority and execution-contract qualification; no scientific or model-performance claim."`
- `honest_verdict`: `"complete_positive_v825_contract"`
- `track`: `"infrastructure"`
- `MODEL_SPECS`: `[]`, `inference_substrate`: `"cpu_deterministic_contract_v825"`, `inference_substrate_class`: `"no_model_load"`, `generated_tokens`: `0`
- `contract_ready_score`: `1`, `online_methods_ready_score`: `1`
- `gate_policy`: `"current_milestone_only_v1"`, `field_principles`: `"readiness": "current_milestone_only"`, `"historical_scores": "immutable"`, `"timing": "measurement_only"`
- `gate_check_summary`: `"checked": 8`, `"complete": true`, `"passed": 8` across `"owned_tests"`, `"zero_preexisting_importers"`, `"ruff_check"`, `"ruff_format"`, `"mypy"`, `"spec_coverage"`, `"owned_coverage"`, `"cold_replay"`
- `current_work_receipts`: `"passed": true` on all 8 required checks
- `owned_statement_coverage`: `"complete": true`, `"percent": 100.0`, `"preexisting_importer_count": 0`
- `health_run`: `"affects_gate": false`, `"failed"` contains `"historical_v816"` and `"direct_consumers_v790_victris"`, `"passed"` contains `"direct_consumers_v788_victris"`, `"wall_time_s": 598.0828682358842`
- `per_unit_rows`: `"name": "gate_policy"` (`"passed": true`), `"name": "forbidden_shared_module_changes"` (`"passed": true`)

## RECOMMENDATION
KEEP

## experiment_9761_v825_pad512_runtime_determinism.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
On the finite six-unit dual-pass qualification for Qwen3.8-27B (Q4_K_M), the pad512 GPU runtime configuration fails full runtime-determinism qualification (`complete_null_v825_pad512_runtime`, `pad512_runtime_ready_score = 0`) due to CPU-alignment failure despite passing dual-pass isolation (`dual_pass_isolation_ready_score = 1`).

## WHAT WOULD REFUTE IT
The headline null verdict would be refuted if every qualification check—including all 12 per-unit conditional/unconditional rows and the aggregate `cpu_alignment_summary`—passed (`passed: true`), or if the reported CPU-alignment failure were an artifact of measurement errors or a non-isolated CPU reference (e.g., `cpu_only_verified: false` or CUDA buffer usage during the CPU run) rather than genuine GPU-vs-CPU divergence. Separately, the positive `dual_pass_isolation_ready_score: 1` sub-score would be refuted if any row in `dual_pass_isolation_rows` showed `passed: false`, `bit_exact: false`, or `max_abs_logit_error > 0.0`. Note that the artifact does not record the exact numeric correlation threshold used to set `passed`, and it elides 9 of 12 `per_unit_rows`, 45 of 48 `dual_pass_isolation_rows`, 33 of 36 `cross_process_rows`, and 9 of 12 `pad_invariance_rows`.

## WAS THAT CHECKED
Yes, for the headline null verdict. The artifact ran 272 live GPU forward calls across 16 model loads and an isolated CPU-only reference (`cpu_only_isolation_receipts` verifies `cpu_only_verified: true`, `cuda_compute_buffer_occurrences: 0`, `offloaded_layers: []`) with empty `measurement_errors`. The failure is directly present in the visible rows: `cpu_alignment_summary` reports `passed: false`, and `per_unit_rows` / `rows` for `unit_index: 0`, `mode: "conditional"` reports `passed: false` with degraded Pearson correlations on `marginal_energy` (`0.9358857046342652`) and `spill` (`0.9631310984002457`), whereas other visible rows (`unit_index: 0` `unconditional` and `unit_index: 1` `conditional`) pass (`passed: true`), showing the gate could pass and was not failed by construction. One visible failing unit is sufficient to back the overall null verdict even with 9 of 12 `per_unit_rows` elided; the numeric pass/fail threshold itself and the 45 elided `dual_pass_isolation_rows` are not shown in this truncated view.

## EVIDENCE
- `"honest_verdict": "complete_null_v825_pad512_runtime"`
- `"verdict_class": "null"`
- `"pad512_runtime_ready_score": 0`
- `"dual_pass_isolation_ready_score": 1`
- `"claim_scope": "Finite six-unit dual-pass qualification; no population-zero error claim."`
- `"verifier_is_oracle": false`
- `"cpu_alignment_summary"`, `"answer_token_count": 892`, `"passed": false`
- `"per_unit_rows"`, `"unit_index": 0`, `"mode": "conditional"`, `"marginal_energy"`, `"pearson": 0.9358857046342652`, `"spill"`, `"pearson": 0.9631310984002457`, `"passed": false`
- `"mode": "unconditional"`, `"passed": true`
- `"cpu_only_isolation_receipts"`, `"cpu_only_verified": true`, `"cuda_compute_buffer_occurrences": 0`, `"measurement_errors": []`
- `"stress_canary_rows"`, `"glitch_count": 0`, `"repeats_run": 200`
- `"dual_pass_isolation_rows"`, `"bit_exact": true`, `"max_abs_logit_error": 0.0`

## RECOMMENDATION
KEEP

## experiment_9762_v825_victris_dasc_efficiency_phase.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
This experiment reports an honest null on arena strength (`complete_null_victris_v26_dasc_efficiency_phase` with `arena_strength_established: false` and zero held-out matches) while claiming only that offline mathematical qualification checks for DASC, efficiency, phase-transition gating, and the 1000 ms tick budget passed, with no superiority or unconditional coverage claim.

## WHAT WOULD REFUTE IT
The null arena-strength claim would be refuted by evidence that `arena_sim` was installed and played held-out matches establishing positive win-rate bounds, or conversely the artifact would be overstated/refuted if it emitted a positive verdict or `arena_strength_established: true` despite zero matches and identical synthetic fixture ratings across archive versions. The offline qualification claim would be refuted by `passed: false` in `dasc_rows`, `efficiency_rows`, or `phase_transition_rows`, failure of `production_allowed` to reject the high-oscillation `beta: 0.75` regime, `max_tick_ms` exceeding 1000 ms, or failing `exit_code` on the gating validation checks (`owned_pytest`, `cold_replay`, `adversarial`, `row_lint`). Note that any stronger comparative superiority claim would require beating a real online conformal rival (such as standard ACI or fixed-window conformal) rather than only the degenerate `full_set` comparator, and any arena-strength claim would require live `arena_sim` matches—both of which this artifact lacks and explicitly disclaims.

## WAS THAT CHECKED
Yes. `simulator_receipt`, `heldout_matches_played`, `matches`, and `win_rate_lower95` directly verify the absence of `arena_sim` and arena matches; `conformal_elo_rows` and `fixture_utility_rows` show identical values across the displayed archive versions (`v1_exp9258`, `v2_exp9272`, `v3_exp9286`) and are explicitly scoped as synthetic fixtures rather than arena strength. Offline qualification is checked in `dasc_rows` (9 streams total, 3 shown), `efficiency_rows` (9 streams total, 3 shown), and `phase_transition_rows` (12 streams total, 3 shown), with `phase_transition_rows` distinguishing `beta: 0.25` and `0.5` (`production_allowed: true`, lower `tail_oscillation`) from `beta: 0.75` (`production_allowed: false`, higher `tail_oscillation`). Latency is checked via `tick_samples_ms` and `max_tick_ms`, and deterministic replay and row-verdict consistency are checked in `validation` (`cold_replay`, `adversarial`, `row_lint`). The artifact lacks competitive non-trivial conformal baselines beyond `full_set`, live arena-sim games, and a non-timed-out full-repository `health_run` (marked `affects_gate: false`), and some trailing array entries are elided in the provided view, none of which falsifies the scoped null verdict.

## EVIDENCE
- `honest_verdict`: `"complete_null_victris_v26_dasc_efficiency_phase"`, `verdict_class`: `"null"`
- `claim_scope`: `"offline mathematical qualification; synthetic Elo is not arena strength"`
- `arena_sim_installed`: `false`, `arena_strength_established`: `false`, `heldout_matches_played`: `0`, `matches`: `[]`, `win_rate_lower95`: `0.0`
- `simulator_receipt`: `authenticated`: `false`, `wheel_observed_sha256`: `null`
- `methodology`: `limitations`: `"No unconditional coverage or superiority theorem; projected DASC theorem was retracted"`, `policy`: `"candidate risk proxies are not match outcomes; shortlist may retain the same energy-minimizing turn"`, `efficiency`: `"2607.26577 Section 3.1; conditional CDFs belong only to evaluator"`
- `verifier_is_oracle`: `false`, `inference_substrate_class`: `"no_model_load"`, `MODEL_SPECS`: `[]`, `generated_tokens`: `0`
- `conformal_elo_rows`: `evidence_scope`: `"synthetic_tactical_fixture_not_arena_sim"`, `bradley_terry_rating`: `1538.6609` across `v1_exp9258`, `v2_exp9272`, `v3_exp9286`
- `dasc_rows`: `passed`: `true`, `miscoverage`: `0.09765625` / `0.1015625`, `absolute_conditional_error`: `0.03485678492964212` / `0.03161505908925204` / `0.04007468951822568`
- `efficiency_rows`: `passed`: `true`, `mean_width`: `1.777612286976628` / `1.743826794237527` / `1.7468073052610293` alongside `full_set` `mean_width`: `2.0`, `miscoverage`: `0.0`
- `phase_transition_rows`: `beta`: `0.25` (`production_allowed`: `true`, `tail_oscillation`: `0.018044899563517403`), `beta`: `0.5` (`production_allowed`: `true`, `tail_oscillation`: `0.05943162264012536`), `beta`: `0.75` (`production_allowed`: `false`, `tail_oscillation`: `0.19908781167224932`), all `passed`: `true` and `drift_recovered`: `true`
- `within_1000ms_budget`: `true`, `max_tick_ms`: `1.086841`
- `validation`: `owned_pytest`, `ruff`, `ruff_format`, `strict_mypy`, `spec_coverage`, `cold_replay`, `adversarial`, `row_lint` all `exit_code`: `0`
- `health_run`: `affects_gate`: `false`, `failed`: `["repository_python_suite_nonzero_exit"]`, `timed_out`: `true`

## RECOMMENDATION
KEEP

## experiment_9763_v825_halueval_general_cohort_authority.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a cohort-authority scaffolding, pre-registration, and receipt artifact that makes no comparative scientific or detector-efficacy claim. Its operational receipts (independent cohort readiness, leak-free sealing before label access, and zero historical exposure overlap) would be refuted if `source_id_overlap_count` or `prose_shingle_overlap_count` were nonzero, if `evaluator_sealed` preceded `public_sealed`, if the selected rows violated the 900-query TRAIN450/CAL150/TEST300 budget, or if owned gates failed. The pre-registered `primary_hypothesis` (that `localized_contrastive_energy` beats `probability_length_rich` on independent TEST300 AUROC and Brier) is explicitly deferred to a future evaluation and is not tested here; refuting it would require a future inference run showing non-positive paired bootstrap lower bounds or higher accepted-risk on TEST300.

## WAS THAT CHECKED
No comparative hypothesis was checked, because the artifact intentionally performs no forward pass, generation, model fitting, or scoring (it lacks logits, AUROC, Brier, logloss, and comparator arm results). The operational cohort-preparation checks were performed and logged: historical exposure screening across 3,407 files (excluding 7 exposed, 5 trivial, and 1 token-exceeding items, with 0 corpus-qualified source-ID overlap and 0 prose-shingle overlap), vocabulary-only tokenizer load and tokenization (`generated_tokens: 0`), role sealing (`public_sealed` at 565.01s before `evaluator_sealed` at 565.12s), and owned gate checks (`owned_tests`, `ruff`, and `ast_zero_preexisting_importers` passed with 100% owned statement coverage, though 7 additional `gate_check_summary` entries are elided and the non-gating repository-wide `health_run` timed out at 300.09s with `affects_gate: false`).

## EVIDENCE
- `"task_id": "exp9763-halueval-general-cohort-authority"`
- `"task_classification": "synthesis_only"`
- `"methodology": "Authenticated human HaluEval/general text. CPU GGUF vocabulary-only model load and exact dual-template tokenization. No forward pass or generation. Public roles sealed before label column projection; no detector efficacy measured."`
- `"scientific_scores": "pre-registered only; no efficacy score measured by this authority"`
- `"inference_substrate": "cpu_qwen38_27b_vocab_only_cohort_authority"`
- `"inference_substrate_class": "model_load_no_generation"`
- `"operation": "model_load"`
- `"vocab_only": true`
- `"generated_tokens": 0`
- `"honest_verdict": "complete_positive_v825_halueval_cohort"`
- `"verdict_class": "positive"`
- `"cohort_authority_ready_score": 1`
- `"independent_cohort_verified": true`
- `"roles_sealed_before_label_access": true`
- `"public_sealed": 565.0121672700625`
- `"evaluator_sealed": 565.1167910080403`
- `"historical_exposure_file_count": 3407`
- `"source_id_overlap_count": 0`
- `"prose_shingle_overlap_count": 0`
- `"eligible_candidate_count": 4494`
- `"question_count": 900`
- `"response_count": 900`
- `"percent_covered": 100.0`
- `"affects_gate": false`
- `"timed_out": true`

## RECOMMENDATION
KEEP

## experiment_9764_halueval_logits_a.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
There is no comparative or empirical claim to refute; this is a pre-execution gate-failure receipt. Its operational status would only be contradicted if all entries in `gates_evaluated` showed `passed: true`, if the reported failed gate had `actual` equal to `expected`, or if the artifact emitted a positive experimental verdict despite never running.

## WAS THAT CHECKED
Yes, against the artifact's own `gates_evaluated` entries and diagnostic fields. The first of three evaluated gates records `passed: false` (`pad512_runtime_ready_score`, `actual: 0` vs `expected: 1`), which is consistent with `gate_check_summary`, `blocked_diagnostic_contract`, `status`, and `honest_verdict`. No model outputs or experimental metrics are present because execution halted at `conductor_pre_gate`.

## EVIDENCE
- `"schema": "blocked_gate_check_v1"`
- `"status": "blocked"`
- `"duration_s": 0.0`
- `"honest_verdict": "blocked_gate_check_failed"`
- `"blocked_at_layer": "conductor_pre_gate"`
- `"gate_check_summary": "gate-unsat(final): 1 of 3 gate(s) failed; first failure: exp9761-pad512-runtime-determinism.pad512_runtime_ready_score (actual=0 == expected=1)"`
- `"artifact_field": "pad512_runtime_ready_score"`
- `"expected": 1`
- `"actual": 0`
- `"passed": false`

## RECOMMENDATION
KEEP

## experiment_9765_halueval_logits_b.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a pre-execution gate-failure receipt recording that the data-collection job did not run; it makes no empirical or comparative claim. The receipt itself would only be contradicted if all entries in `gates_evaluated` had passed (e.g., `pad512_runtime_ready_score` observed `1 == 1`) while the artifact still reported a blocked failure.

## WAS THAT CHECKED
Yes, at the receipt-consistency level: `gates_evaluated` lists all three upstream preconditions and confirms that `exp9761-pad512-runtime-determinism.pad512_runtime_ready_score` evaluated `0 == 1` (`passed: false`) while the other two gates passed, matching `gate_check_summary`, `status`, and `honest_verdict`. No model run, logit collection, or experimental evaluation was executed.

## EVIDENCE
- `"schema": "blocked_gate_check_v1"`
- `"status": "blocked"`
- `"honest_verdict": "blocked_gate_check_failed"`
- `"duration_s": 0.0`
- `"blocked_at_layer": "conductor_pre_gate"`
- `"gate_check_summary": "gate-unsat(final): 1 of 3 gate(s) failed; first failure: exp9761-pad512-runtime-determinism.pad512_runtime_ready_score (actual=0 == expected=1)"`
- `"artifact_field": "pad512_runtime_ready_score"`
- `"expected": 1`
- `"actual": 0`
- `"passed": false`

## RECOMMENDATION
KEEP

## experiment_9766_halueval_logits_c.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a pre-gate failure receipt for a planned data-collection job (`Exp9766`) that never executed, so it makes no empirical or comparative claim. Its only factual assertion is that execution was blocked because an upstream readiness gate failed; that receipt would be refuted only if all entries in `gates_evaluated` had `passed: true` or if the cited failed gate (`pad512_runtime_ready_score`) had `actual` equal to `expected`. Because the experiment did not run, the artifact lacks experimental results, model outputs, and comparator arms.

## WAS THAT CHECKED
Yes, for the receipt itself: `gates_evaluated` records all 3 upstream prerequisite checks, showing 2 passed (`dual_pass_isolation_ready_score` and `cohort_authority_ready_score`) and 1 failed (`pad512_runtime_ready_score`, observed `0` vs expected `1`), which matches `gate_check_summary`, `blocked_diagnostic_contract`, and `honest_verdict`. No scientific claim or evaluation was run or checked because execution halted at `conductor_pre_gate` with `duration_s: 0.0`.

## EVIDENCE
- `"schema": "blocked_gate_check_v1"`
- `"status": "blocked"`
- `"honest_verdict": "blocked_gate_check_failed"`
- `"blocked_at_layer": "conductor_pre_gate"`
- `"duration_s": 0.0`
- `"gate_check_summary": "gate-unsat(final): 1 of 3 gate(s) failed; first failure: exp9761-pad512-runtime-determinism.pad512_runtime_ready_score (actual=0 == expected=1)"`
- `"artifact_field": "pad512_runtime_ready_score"`
- `"expected": 1`
- `"actual": 0`
- `"passed": false`

## RECOMMENDATION
KEEP

## experiment_9772_v825_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is an administrative reconciliation receipt making no comparative scientific or performance claim: no models are loaded, no inference is run, zero independent statistical groups are evaluated, and every scientific/service summary is explicitly recorded as missing or null with current science paper readiness set to false. For the narrower administrative receipt itself (that v825 slot reconciliation and owned-code checks completed cleanly), refutation would be an unauthenticated upstream artifact, a failing owned-code gate (tests, linter, importer check, or incomplete owned coverage), or an upstream null/missing slot being silently promoted into a positive scientific result or zero-filled metric. (Note that downstream tooling reading `verdict_class` or `complete_positive_*` without checking `task_classification` and `claim_scope` could mistake an administrative receipt for a positive empirical result, though the artifact itself makes no such claim.)

## WAS THAT CHECKED
Yes, for the administrative receipt checks: `preconditions_checked`, `gate_check_summary`, `owned_statement_coverage`, and `publication_gates` record passing input authentication, owned tests, zero preexisting importers, ruff, 100% owned statement coverage, and historical publication gates; `continuation_decisions`, `science_operands`, and the five domain summaries preserve upstream nulls (`9761`, `9762`) and missing slots (`9767`–`9771`) as `null` or `missing` rather than zero-filling or promoting them. Note that this artifact excerpt elides 7 of 10 `gate_check_summary` entries and 10 of 13 rows in `outcome_rows`/`per_unit_rows`/`rows`, and the non-gating `health_run` suites (`historical_e2e` and `repository_health`) timed out (`exit_code: -9`, `affects_gate: false`). No comparative scientific hypothesis, model inference, or baseline comparison was checked because the artifact performs and claims none.

## EVIDENCE
- `claim_scope`: `"Administrative reconciliation only; upstream nulls, blocks and missing measurements remain unchanged."`
- `task_classification`: `"synthesis_only"`
- `inference_substrate_class`: `"no_model_load"`
- `MODEL_SPECS`: `[]`
- `operation`: `"authenticate_and_reconcile_twelve_upstream_slots"`, `forward_calls`: `0`, `generated_tokens`: `0`, `model_loads`: `0`
- `effective_independent_groups`: `0`, `unit`: `"administrative outcome slots"`
- `current_science_paper_ready`: `false`
- `independent_generalization_score`: `null`, `service_cost_ready_score`: `null`
- `current_measurement`: `false`, `disposition`: `"missing"`, `disposition`: `"null"` (across `cost_summary`, `halueval_science_summary`, `pad512_runtime_summary`, `shifted_learning_summary`, and `victris_summary`)
- `scientific_success_inferred`: `false` (on all visible `outcome_rows` / `per_unit_rows` / `rows`)
- `honest_verdict`: `"complete_positive_v825_reconciliation"`, `verdict_class`: `"positive"`, `reconciliation_ready_score`: `1`, `authenticated_inputs`: `true`, `gate_policy`: `"current_milestone_only_v1"`
- `affects_gate`: `false` (on `health_run`)

## RECOMMENDATION
KEEP
