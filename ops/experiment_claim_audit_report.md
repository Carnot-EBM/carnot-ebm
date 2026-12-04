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

## experiment_9785_v827_contract.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is an infrastructure scaffolding and qualification-receipt artifact making no scientific, model-performance, or comparative claim, so there is no empirical hypothesis to refute; it lacks models, benchmark datasets, and baseline comparators by design. Its operational readiness receipt would only be contradicted if any of the 8 required gating checks failed (`passed: false` or non-zero exit code), if `owned_statement_coverage` had missing lines or preexisting importers, if `historical_contract_inputs_unmodified` were `false`, or if any `per_unit_rows` contract check (or retained-artifact check truncated past the excerpt end, such as `v825_cohort_retained_score` or `v826_runtime_retained_score`) failed.

## WAS THAT CHECKED
Yes, for the operational qualification checks present in the excerpt: all 8 required checks in `gate_check_summary`, `current_work_receipts`, and `gating_checks` ran and exited cleanly with `passed: true`; `owned_statement_coverage` checked all 3 owned files at `100.0` percent with `preexisting_importer_count: 0`; `historical_contract_inputs_unmodified` is `true`; and the visible `per_unit_rows` entries `gate_policy` and `forbidden_shared_module_changes` are `passed: true`. The `health_run` section records 41 timed-out historical test suites (`exit_code: -9`, `timed_out: true`, `passed: false` under `deadline_s: 30`) and 24 `not_run` suites, but `health_run` is explicitly non-gating (`affects_gate: false`) under `gate_policy: "current_milestone_only_v1"`. No comparative or empirical controls are checked because no comparative claim is made, and the excerpt is truncated mid-`per_unit_rows` so trailing rows and top-level keys after `per_unit_rows` are not shown.

## EVIDENCE
- `methodology_note`: `"Deterministic authority and execution-contract qualification; no scientific or model-performance claim."`
- `honest_verdict`: `"complete_positive_v827_contract"`
- `inference_substrate`: `"cpu_v827_contract_qualification"`
- `inference_substrate_class`: `"no_model_load"`
- `MODEL_SPECS`: `[]`
- `generated_tokens`: `0`
- `track`: `"infrastructure"`
- `contract_ready_score`: `1`
- `gate_policy`: `"current_milestone_only_v1"`
- `field_principles`: `readiness`: `"current_milestone_only"`
- `gate_check_summary`: `checked`: `8`, `complete`: `true`, `passed`: `8`
- `owned_statement_coverage`: `complete`: `true`, `percent`: `100.0`, `preexisting_importer_count`: `0`
- `historical_contract_inputs_unmodified`: `true`
- `health_run`: `affects_gate`: `false`

## RECOMMENDATION
KEEP

## experiment_9786_v827_halueval_logits_a.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a blinded data-collection and readiness receipt artifact for HaluEval Shard A logits rather than a comparative or efficacy claim; it intentionally lacks labels, ground-truth scoring, and comparator/baseline arms. Treated strictly as a collection-integrity receipt, readiness would be falsified by failed or incomplete forward calls, non-zero logit drift on the five end-of-shard repeatability spot checks or cross-run comparison against Exp9776, unintended token generation, unauthorized label access, missing raw-pair archives, or incomplete item rows.

## WAS THAT CHECKED
Not applicable for any comparative or efficacy claim, since none is made and the artifact lacks labels, scoring against ground truth, and rival baselines by design. For the underlying collection-integrity and determinism receipt, yes: forward counts and failures are checked in `current_work_receipts[0].invocation_counts` (610 attempted/completed, 0 failed: 600 collection + 10 spot-check), within-run repeatability in `spot_check_rows` and `spot_check_max_abs_logit_error` (0.0 across 5 evenly spaced items), cross-run repeatability in `cross_run_vs_exp9776_max_abs_diff` (0.0), blinding and zero-generation constraints in `label_access_count`, `preconditions_checked.label_files_unopened`, and `generated_tokens`, archiving in `raw_pair_archive_count` (30 of 300), and item completion in `per_unit_rows`/`rows` (though 297 of 300 rows and 7 of 10 `gate_check_summary` entries are elided in this view, and the non-gating `health_run` checks `e2e_018_021` and `repository_health` timed out under `gate_policy: "current_milestone_only_v1"` with `affects_gate: false`).

## EVIDENCE
- `methodology`: `Readiness describes collection integrity; no efficacy claim.`
- `"honest_verdict": "complete_positive_v827_halueval_logits_a"`
- `"verdict_class": "positive"`
- `"logits_a_ready_score": 1`
- `"label_access_count": 0`
- `"label_files_unopened": true`
- `"generated_tokens": 0`
- `"item_count": 300`
- `"forward_count": 600`
- `"forward_calls_attempted": 610`
- `"forward_calls_completed": 610`
- `"forward_calls_failed": 0`
- `"spot_check_forward_count": 10`
- `"spot_check_max_abs_logit_error": 0.0`
- `"cross_run_vs_exp9776_max_abs_diff": 0.0`
- `"raw_pair_archive_count": 30`
- `"absolute_metric": 1.0`
- `"status": "completed"`
- `"verifier_is_oracle": false`

## RECOMMENDATION
KEEP

## experiment_9787_v827_victris_shiftjev_pause_d2d.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
This is an honest null result (`complete_null_victris_v28_shiftjev_pause_d2d`, `verdict_class: "null"`): no arena simulator or model inference ran and arena strength is not established, while offline mathematical qualification checks (ShiftJEV gain gating, Pause-Reflect CRC selective answering, D2D conformal coverage, offline synthetic conformal Elo, and tick-latency/code gates) passed within their explicitly offline synthetic scope.

## WHAT WOULD REFUTE IT
The headline null and scoped offline qualification claim would be refuted if: (1) the artifact emitted a positive verdict token or claimed arena strength despite having no simulator, no model load, and zero held-out arena matches; (2) the ShiftJEV gate accepted the `forgetting` or `weak` negative-control streams or rejected the `genuine` stream; (3) Pause-Reflect CRC failed to control unconditional `confident_error_rate` near its calibration target under `aligned`, `uninformative`, or `inverted` streams or failed to beat `majority_vote_accuracy` on `aligned`; (4) D2D conformal coverage failed on `stationary`/`abrupt` streams or `conformal_elo_summary` failed coverage on its independent synthetic evaluation split; (5) tick latency exceeded 1000 ms or any gating validation command (`owned_pytest`, `strict_mypy`, `cold_replay`, `adversarial`, `row_lint`) exited non-zero; or (6) elided rows in `shiftjev_rows`, `pause_reflect_rows`, `d2d_rows`, or `gate_check_summary` contained failing rows inconsistent with the summary. Note that the artifact lacks live arena matches, a loaded LLM, and a completed full-repository test suite (which timed out in `health_run`), so it cannot support any arena-strength or repository-wide claim—none of which it makes.

## WAS THAT CHECKED
Yes, for every claim actually made. Downstream-consumable verdict fields explicitly record a null verdict (`honest_verdict`, `verdict_class`) with `arena_sim_installed` and `arena_strength_established` set to `false` and `heldout_matches_played` set to `0`, and `verifier_is_oracle` is `false`. Offline qualification checks were genuinely falsifiable and tested against negative controls and comparators: `shiftjev_rows` tests `genuine` (accepted) alongside `forgetting` and `weak` (both rejected); `pause_reflect_rows` compares `weighted_vote_accuracy` against `majority_vote_accuracy` and evaluates `uninformative` and `inverted` streams (where answering drops to `440/1024` and `176/1024` to keep unconditional `confident_error_rate` near ~0.10); `d2d_rows` checks `stationary`, `gradual` (transparently reporting `-0.052` gap, matching the caveat that arbitrary drift has no exact conditional guarantee), and `abrupt` streams; `conformal_elo_summary` uses separate `calibration_n` (`1024`) and `evaluation_n` (`1024`) splits; latency is measured (`max_tick_ms` under 2 ms vs 1000 ms budget); and all listed gating checks in `validation` exited `0`, including `row_lint` and `adversarial` (which cover the 9 `shiftjev_rows`, 6 `pause_reflect_rows`, 9 `d2d_rows`, and 13 `gate_check_summary` entries elided from this JSON excerpt). The full `repository_python_suite` timed out in `health_run`, which is transparently logged as non-gating under `current_milestone_only_v1`.

## EVIDENCE
- `honest_verdict`: `"complete_null_victris_v28_shiftjev_pause_d2d"`, `verdict_class`: `"null"`, `claim_scope`: `"offline mathematical qualification; offline synthetic Elo is not arena strength"`
- `arena_sim_installed`: `false`, `arena_strength_established`: `false`, `heldout_matches_played`: `0`, `inference_substrate`: `"cpu_victris_v28_offline"`, `inference_substrate_class`: `"no_model_load"`, `generated_tokens`: `0`, `task_classification`: `"synthesis_only"`, `verifier_is_oracle`: `false`
- `victris_v28_ready_score`: `1`, `within_1000ms_budget`: `true`, `max_tick_ms`: `1.698892`
- `shiftjev_rows`: `"stream": "genuine"` (`"accepted": true`, `"gain_lower_bound": 0.5124135851987808`, `"passed": true`), `"stream": "forgetting"` (`"accepted": false`, `memory_gain_lower_bounds` includes `-0.7103879732723763`, `"passed": true`), `"stream": "weak"` (`"accepted": false`, `"gain_lower_bound": -0.05323277126257411`, `"passed": true`)
- `pause_reflect_rows`: `"stream": "aligned"` (`"weighted_vote_accuracy": 0.93359375`, `"majority_vote_accuracy": 0.68359375`, `"confident_error_rate": 0.06640625`, `"passed": true`), `"stream": "uninformative"` (`"answered": 440`, `"confident_error_rate": 0.1064453125`, `"passed": true`), `"stream": "inverted"` (`"answered": 176`, `"weighted_vote_accuracy": 0.275390625`, `"confident_error_rate": 0.0947265625`, `"passed": true`)
- `d2d_rows`: `"nominal_target": 0.9`, `"stream": "stationary"` (`"empirical_coverage": 0.9034090909090909`, `"passed": true`), `"stream": "gradual"` (`"empirical_coverage": 0.8480113636363636`, `"passed": true`), `"stream": "abrupt"` (`"empirical_coverage": 0.9048295454545454`, `"passed": true`)
- `conformal_elo_summary`: `"evidence_scope": "offline_synthetic_elo_not_arena_strength"`, `"interval_assumption": "IID synthetic pair/outcome mixture independent of fitting; no arena guarantee"`, `"calibration_n": 1024`, `"evaluation_n": 1024`, `"heldout_interval_coverage": 0.9140625`, `"passed": true`
- `validation`: `"name": "owned_pytest"`, `"name": "cold_replay"`, `"name": "adversarial"`, `"name": "row_lint"` all with `"exit_code": 0`; `health_run`: `"affects_gate": false`, `"timeouts"` containing `"repository_python_suite"`, `gate_policy`: `"current_milestone_only_v1"`

## RECOMMENDATION
KEEP

## experiment_9788_v827_halueval_admission.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a data-admission and tensor-reduction receipt artifact (`synthesis_only`, `no_model_load`, `verdict_class: "null"`) that explicitly makes no predictive efficacy or comparative claim, so there is no scientific or comparative claim to refute. Treated strictly as an operational provenance receipt, it would be refuted by a non-zero float64 recomputation discrepancy (`max_abs_recompute_diff > 0` or non-zero `feature_diffs`), opened evaluator labels (`label_access_count > 0` or `evaluator_labels_unopened` false), unauthorized model invocation or training (`model_invoked` or `training_started` true), failed seal/coverage/runtime preconditions, or incomplete raw-pair rows. Note also that the artifact lacks any definition or pass threshold for `admission_ready_score` (which is `0`) and elides 87 of 90 rows and 7 of 10 gate checks.

## WAS THAT CHECKED
No comparative or predictive hypothesis was tested: no model was loaded, no training ran, no labels were opened, and no comparator arms exist. The operational admission and deterministic recomputation checks were checked and recorded in `preconditions_checked`, `current_work_receipts`, `rows`/`per_unit_rows` (3 of 90 entries visible, 87 elided), and `gate_check_summary` (3 of 10 entries visible, 7 elided; the separate `repository_health` run timed out with `affects_gate` set to `false`). Whether the elided 87 rows and 7 gate checks all pass, and why `admission_ready_score` is `0`, cannot be verified from the elided excerpt alone.

## EVIDENCE
- `task_classification`: `"synthesis_only"`
- `verdict_class`: `"null"`
- `honest_verdict`: `"complete_null_v827_halueval_admission"`
- `methodology`: `"Deterministic synthesis of authenticated public HaluEval/general evidence. All90 archived conditional/unconditional float32 NPY pairs reduced in float64 with Exp9763 formulas before training or label inspection. Sealed static and length-ordered online feature views only; no predictive efficacy claim."`
- `inference_substrate_class`: `"no_model_load"`, `model_invoked`: `false`, `operation`: `"authenticated_archived_tensor_reduction"`
- `label_access_count`: `0`, `evaluator_labels_unopened`: `true`, `training_started`: `false`, `verifier_is_oracle`: `false`
- `public_seal_authenticated`: `true`, `exact_900_item_coverage`: `true`, `uniform_exp9774_runtime`: `true`
- `admitted_question_count`: `900`, `admitted_response_count`: `900`, `designated_raw_pair_count`: `90`, `max_abs_recompute_diff`: `0.0`, `admission_ready_score`: `0`

## RECOMMENDATION
KEEP

## experiment_9789_prospective_contrastive_energy.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a pre-gate receipt artifact recording that execution was blocked before any experiment ran, so it makes no empirical or comparative claim about the arms named in the title. The only factual record it makes—that an upstream admission gate failed—would be refuted if `gates_evaluated` showed all gates passing (`passed: true`) or if `actual` equaled `expected` on the cited failed gate.

## WAS THAT CHECKED
Yes, directly in `gates_evaluated`: two upstream gates were evaluated, `exp9785-contract` passed (`actual: 1`, `expected: 1`, `passed: true`) and `exp9788-halueval-admission` failed (`actual: 0`, `expected: 1`, `passed: false`), matching `gate_check_summary` and `blocked_diagnostic_contract`. No model fitting, calibration, or evaluation rows exist because execution stopped at `conductor_pre_gate`.

## EVIDENCE
- `schema`: `blocked_gate_check_v1`
- `status`: `blocked`
- `honest_verdict`: `blocked_gate_check_failed`
- `blocked_at_layer`: `conductor_pre_gate`
- `duration_s`: `0.0`
- `gate_check_summary`: `gate-unsat(final): 1 of 2 gate(s) failed; first failure: exp9788-halueval-admission.admission_ready_score (actual=0 == expected=1)`
- `gates_evaluated` entry 1: `upstream`: `exp9788-halueval-admission`, `artifact_field`: `admission_ready_score`, `op`: `==`, `expected`: `1`, `actual`: `0`, `passed`: `false`
- `gates_evaluated` entry 2: `upstream`: `exp9785-contract`, `artifact_field`: `static_methods_ready_score`, `op`: `==`, `expected`: `1`, `actual`: `1`, `passed`: `true`

## RECOMMENDATION
KEEP

## experiment_9790_shifted_stream_self_learning.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a pre-gate blocking receipt recording that the experiment did not execute; it makes no empirical or comparative claim. The blocking receipt itself would only be refuted if all entries in `gates_evaluated` showed `passed: true` (with `actual` matching `expected`) while still reporting `status: "blocked"` and `honest_verdict: "blocked_gate_check_failed"`, or if experimental results were claimed despite zero execution. Because the run stopped before execution, the artifact lacks any experimental rows, baselines, or outcome metrics for the method described in `title`.

## WAS THAT CHECKED
Yes, for the receipt's internal consistency: `gates_evaluated` lists both prerequisite gates and shows 1 of 2 failing (`exp9788-halueval-admission` with `actual: 0` vs `expected: 1`, `passed: false`) and 1 passing (`exp9785-contract`, `passed: true`), matching `gate_check_summary` and `blocked_diagnostic_contract`. No experimental hypothesis was checked because execution was halted at `conductor_pre_gate`.

## EVIDENCE
- `"schema": "blocked_gate_check_v1"`
- `"status": "blocked"`
- `"duration_s": 0.0`
- `"honest_verdict": "blocked_gate_check_failed"`
- `"blocked_at_layer": "conductor_pre_gate"`
- `"gate_check_summary": "gate-unsat(final): 1 of 2 gate(s) failed; first failure: exp9788-halueval-admission.admission_ready_score (actual=0 == expected=1)"`
- `"upstream": "exp9788-halueval-admission"`
- `"artifact_field": "admission_ready_score"`
- `"expected": 1`
- `"actual": 0`
- `"passed": false`
- `"upstream": "exp9785-contract"`
- `"passed": true`

## RECOMMENDATION
KEEP

## experiment_9794_v827_halueval_dialogue_cohort_authority.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
There is no comparative or scientific efficacy claim in this artifact to refute; the artifact is a dataset cohort-sealing and pre-registration receipt (`V828 HaluEval/dialogue` is deferred to a future run). Its status as a non-claiming null scaffolding receipt would only be contradicted if it reported a positive verdict or measured efficacy without model execution, if evaluator labels were opened or derived before the public role seal, or if cohort integrity checks (duplicate/exposure exclusion, overlap counts, role counts) failed. By design, the artifact lacks model inference outputs, feature values, evaluator labels, comparator arm results, and bootstrap efficacy statistics.

## WAS THAT CHECKED
No for scientific/comparative refutation, because no detector or hypothesis is evaluated here (no model weights are loaded, no forward pass is run, and the evaluator label vault remains unopened). Yes for the scaffolding and cohort-authority integrity checks: public-before-evaluator sealing order is recorded in `phase_timings_s` (`public_sealed` < `evaluator_sealed`), overlap checks are recorded in `source_id_overlap_count` and `prose_shingle_overlap_count`, split accounting is recorded in `role_counts` and `excluded_counts`, and owned code gates are recorded in `gate_check_summary` and `owned_statement_coverage` (note that 897 of 900 rows and 8 gate entries are elided in the provided excerpt, and the non-gating repository-wide `health_run` timed out).

## EVIDENCE
- `"honest_verdict": "complete_null_v827_halueval_dialogue_cohort_authority"`
- `"verdict_class": "null"`
- `"task_classification": "synthesis_only"`
- `"inference_substrate_class": "no_model_load"`
- `"dialogue_cohort_authority_ready_score": 0`
- `"generated_tokens": 0`
- `"MODEL_SPECS": []`
- `"evaluator_labels_unopened": true`
- `"roles_sealed_before_label_access": true`
- `"methodology": "Authenticated HaluEval/dialogue text. CPU GGUF vocabulary metadata read; no inference weights loaded and exact dual-template tokenization. No forward pass or generation. Public roles sealed before evaluator label derivation; evaluator vault never opened; no detector efficacy measured."`
- `"scientific_scores": "pre-registered only; no efficacy score measured by this authority"`
- `"public_sealed": 558.5510636169929`
- `"evaluator_sealed": 558.5855453340337`
- `"source_id_overlap_count": 0`
- `"prose_shingle_overlap_count": 0`

## RECOMMENDATION
KEEP

## experiment_9795_v827_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is an administrative synthesis/receipt artifact that makes no scientific or comparative claim about any model or method. Its only operational assertion—that upstream v827 slots were authenticated and reconciled without altering upstream dispositions and that owned capstone code checks passed—would be refuted if any upstream null/blocked/missing slot were promoted to a scientific pass, if input authentication or owned code gates failed, or if a downstream aggregator treated the positive verdict token (`complete_positive_v827_reconciliation` / `positive`) or historical `publication_gates.paper_ready` as v827 scientific success despite missing slots (9791, 9792, 9793), blocked/null slots (9787, 9790, 9794), and timed-out repository health runs.

## WAS THAT CHECKED
Yes, for the administrative receipt itself: `preconditions_checked.authenticated_inputs` passed, `gate_check_summary` passed (`owned_tests`, `zero_preexisting_importers`, `ruff`, plus 7 elided checks), `owned_statement_coverage` reached 100%, and every scientific domain summary (`cost_summary`, `dialogue_cohort_summary`, `halueval_science_summary`, `rust_parity_summary`, `shifted_learning_summary`, `victris_summary`) explicitly preserves its `missing`, `blocked`, or `null` disposition with `current_measurement: false` and `current_science_paper_ready: false`. No comparative or scientific test was run (no models loaded, no baselines, `effective_independent_groups` is 0, and `science_operands` are both null); additionally, 8 of 11 entries in `outcome_rows` are elided in this view, 3 upstream slots (9791, 9792, 9793) are absent, and both repository health suites (`historical_e2e`, `repository_health`) timed out with `exit_code: -9` under `affects_gate: false`.

## EVIDENCE
- `claim_scope`: `"Administrative reconciliation only; upstream nulls, blocks and missing measurements remain unchanged."`
- `task_classification`: `"synthesis_only"`
- `honest_verdict`: `"complete_positive_v827_reconciliation"`, `verdict_class`: `"positive"`, `reconciliation_ready_score`: `1`
- `current_science_paper_ready`: `false`
- `inference_substrate_class`: `"no_model_load"`, `MODEL_SPECS`: `[]`, `generated_tokens`: `0`
- `current_work_receipts`: `operation`: `"authenticate_and_reconcile_ten_upstream_slots"`, `forward_calls`: `0`, `generated_tokens`: `0`, `model_loads`: `0`
- `sample_size_budget`: `unit`: `"administrative outcome slots"`, `intended`: `11`, `attempted`: `11`, `completed`: `11`, `failed`: `0`, `effective_independent_groups`: `0`
- `science_operands`: `independent_generalization_score`: `null`, `service_cost_ready_score`: `null`
- `preconditions_checked`: `authenticated_inputs`: `true`, `gate_scope`: `"current_owned_code_only"`, `inference_required`: `false`, `missing_upstream_slots` containing `9791`, `9792`, `9793`
- `continuation_decisions` and domain summaries: `current_measurement`: `false`, `disposition`: `"missing"`, `"blocked"`, `"null"`
- `outcome_rows`: `scientific_success_inferred`: `false`
- `gate_check_summary`: `name`: `"owned_tests"`, `"zero_preexisting_importers"`, `"ruff"`, each with `passed`: `true`; `owned_statement_coverage`: `complete`: `true`, `percent`: `100.0`
- `health_run`: `affects_gate`: `false`, `passed`: `[]`, `failed` entries `name`: `"historical_e2e"` and `"repository_health"` with `exit_code`: `-9`, `passed`: `false`, `timed_out`: `true`

## RECOMMENDATION
KEEP
