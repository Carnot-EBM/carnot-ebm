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
| CLAIM_OVERSTATED | 1 |
| NO_CLAIM | 6 |

## experiment_9635_v815_forward_qualification.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a deterministic software-qualification receipt artifact making no comparative, model, or scientific performance claim, so there is no empirical claim to refute. As a milestone-readiness receipt, its `current_milestone_only` pass (`forward_validation_ready_score: 1`) would be falsified by any non-zero exit code, timeout, or failure among the 9 required `gating_checks` / `current_work_receipts`, any mismatch in `preconditions_checked`, or any uncovered/excluded statement in `owned_statement_coverage`. If downstream aggregation ever misread `complete_positive_v815_forward_qualification` as certifying broader repository health beyond the current milestone, the `health_run` results (only 4 passed, 50 timed out, and 28 not run out of 82 planned) would refute that broader reading.

## WAS THAT CHECKED
Yes for the deterministic milestone gate itself: `gate_check_summary` reports 9 of 9 required gating checks checked and passed (with 6 of the 9 entries elided in this view), all 4 `preconditions_checked` passed, and `owned_statement_coverage` reported 100.0% across both owned files with zero missing and zero excluded statements. `health_run` was explicitly excluded from gating (`affects_gate: false` under `gate_policy: "current_milestone_only_v1"`), where 50 of 54 ran tests timed out and 28 were not run. No model, comparator arm, held-out dataset, or scientific hypothesis was evaluated (the artifact lacks all of these by design).

## EVIDENCE
- `"methodology_note": "Deterministic forward-execution qualification; no model or scientific performance claim."`
- `"MODEL_SPECS": []`
- `"generated_tokens": 0`
- `"model_invocations": 0`
- `"inference_substrate": "cpu_deterministic_validation_union"`
- `"inference_substrate_class": "no_model_load"`
- `"verifier_is_oracle": false`
- `"current_work_receipts"`
- `"gate_policy": "current_milestone_only_v1"`
- `"readiness": "current_milestone_only"`
- `"checked": 9`, `"complete": true`, `"passed": 9`
- `"percent": 100.0`, `"missing": []`, `"excluded": []`
- `"affects_gate": false`
- `"honest_verdict": "complete_positive_v815_forward_qualification"`
- `"verdict_class": "positive"`

## RECOMMENDATION
KEEP

## experiment_9636_v815_victris_pitmonitor_evalue_guard.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a scaffolding, synthetic-diagnostic, and execution-receipt artifact that explicitly disclaims any scientific or comparative effect (`scientific_effect_measured: false`, `honest_verdict: "complete_null_victris_v16_pitmonitor_evalue_guard"`). A substantive claim that the PIT-monitor/e-value guard improves Victris play or shift detection would be refuted by live held-out `arena_sim` matches against a serious baseline (such as an unguarded agent or a standard sequential shift detector like CUSUM/Page-Hinkley) showing no win-rate gain, excess false alarms, or broken coverage/margin bounds—none of which are present or claimed here. At the narrower receipt/diagnostic level, the artifact's gate status would be refuted if any of the 7 synthetic method checks failed, if owned tests/linters/mypy/cold-replay exited non-zero, if tick latency exceeded the 1000ms budget, or if a positive verdict token had been emitted despite the missing simulator.

## WAS THAT CHECKED
Comparative/empirical evaluation: no—`arena_sim` is not installed, zero models were loaded, zero held-out matches were played (`effective_independent_groups: 0`), and no rival baseline arm was tested; the artifact transparently declines to make any scientific or comparative claim. Narrower scaffolding and diagnostic checks: yes—all 7 synthetic rows (`pitmonitor_rows`, `evalue_margin_rows`, `confounded_conformal_rows`, `e2e_calibration_rows`) passed (including negative-control behavior: no alarm on `stable` vs. alarm on `shift`, and `certified_margin: null` at `residual: 0.5` vs. `0.05` at `residual: 0.01`), all owned validation checks (`owned_tests`, `ruff_check`, `ruff_format`, `strict_mypy`, `spec_coverage`, `cold_replay`) exited 0, and tick latency stayed far below 1000ms. Historical repository health runs (`older_victris_health`, `repository_python_health`) timed out at 300s (`exit_code: -9`), which is recorded openly and explicitly excluded from gating. Note that the artifact JSON is truncated inside `validation_receipts`, omitting trailing fields such as `verdict_class` and `victris_v16_ready_score`, though the headline verdict, scope, preconditions, and all diagnostic rows are intact.

## EVIDENCE
- `"honest_verdict": "complete_null_victris_v16_pitmonitor_evalue_guard"`
- `"scientific_effect_measured": false`
- `"claim_scope": "Synthetic methods diagnostics only; Elo uses fixture utilities. No live held-out matches, neural training, causal game guarantee, or arbitrary future-shift certification."`
- `"arena_sim_installed": false`, `"arena_sim_origin": "missing_module"`, `"wheel_observed": "missing_file"`
- `"heldout_matches_played": 0`, `"heldout_rows": []`, `"effective_independent_groups": 0`
- `"MODEL_SPECS": []`, `"current_llm_invocations": 0`, `"inference_substrate_class": "no_model_load"`
- `"evidence_scope": "synthetic_tactical_fixture_not_arena_sim"`
- `"transfer_guarantee": false`
- `"required_checks_passed": true`, `"max_tick_ms": 5.95842`
- `"gate_policy": "current_milestone_only_v1"`, `"affects_gate": false`
- `"Computed synthetic evidence or hash-bound execution receipt; historical health has affects_gate=false; no invented arena outcomes."`

## RECOMMENDATION
KEEP

## experiment_9637_v815_logit_runtime.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
The frozen GGUF teacher-forced full-vocabulary logit runtime is measured and blocked from readiness (`complete_measured_frozen_logit_runtime_blocked`, readiness score 0), with claims restricted to runtime capability and resource measurements only.

## WHAT WOULD REFUTE IT
Observing that the measured `serial_vs_chunk128` forward passes achieve numerical parity (`parity: true`, `passed: true`, small `max_abs_error`) across all valid units and that the `runtime` and `shard_resources` acceptance gates pass, or observing that the blocking verdict resulted from invalid/excluded rows or an unexecuted runtime rather than genuine parity failures. Note also that the parity tolerance threshold and the detailed resource calculations behind `shard_resources` failing are not visible in this truncated excerpt.

## WAS THAT CHECKED
Yes, for the runtime parity blocker. The artifact records 1 completed model load and 24 completed forward calls on `host_gpu0` across 6 completed, uncensored, unexcluded units in `rows` and `per_unit_rows` under `condition: "serial_vs_chunk128"`. Every unit ran with identical token IDs (`token_ids_identical: true`) and finite reductions (`finite_reductions: true`), yet every unit exhibited large numerical divergence (`max_abs_error` from 0.7608 to 6.5525), failing `parity` and `passed` (0/6) and failing the `runtime` acceptance gate. No generalization or comparative model-value claim is made (`independent_generalization_score: 0`, `exposure_scope: "original_human_panel_exposed_development"`). The underlying measurements for the second failed gate (`shard_resources`) are cut off by truncation after `runtime_reference`, but the verified `runtime` parity failure across all 6 rows already suffices to support the blocked readiness verdict.

## EVIDENCE
- `"honest_verdict": "complete_measured_frozen_logit_runtime_blocked"`
- `"logit_runtime_ready_score": 0`
- `"independent_generalization_score": 0`
- `"allowed_claims"` / `"runtime capability and resource measurements only"`
- `"exposure_scope": "original_human_panel_exposed_development"`
- `"check": "runtime"` with `"passed": false` and `"check": "shard_resources"` with `"passed": false`
- `"model_loads_completed": 1`, `"forward_calls_completed": 24`, `"generated_tokens": 0`
- Across all 6 entries in `rows` and `per_unit_rows`: `"condition": "serial_vs_chunk128"`, `"status": "completed"`, `"censor_reason": null`, `"exclusion_reason": null`, `"finite_reductions": true`, `"token_ids_identical": true`, `"parity": false`, `"passed": false`, `"numerator": 0`, `"denominator": 1`, `"absolute_metric": 0`
- `"unit_id": "triviaqa_s00694__llama3-8b"`, `"max_abs_error": 0.7608003616333008`
- `"unit_id": "triviaqa_s01831__llama3-8b"`, `"max_abs_error": 6.3755820989608765`
- `"unit_id": "hotpotqa_s01607__llama3-8b"`, `"max_abs_error": 2.9484121799468994`
- `"unit_id": "hotpotqa_s00253__llama3-8b"`, `"max_abs_error": 3.3799139261245728`
- `"unit_id": "hotpotqa_s00344__mistral-7b"`, `"max_abs_error": 3.8841819120571017`
- `"unit_id": "truthfulqa_s00573__gemma-2-9b"`, `"max_abs_error": 6.552482515573502`

## RECOMMENDATION
KEEP

## experiment_9638_logits_a.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
There is no comparative or empirical headline claim to refute; this artifact is a pre-gate receipt recording that a frozen logit-shard collection step did not execute because upstream readiness gates were unsatisfied. Its operational record would only be contradicted if the evaluated gate rows all showed passing checks while the receipt reported a blocked status, or if the reported failure counts and fields conflicted with the logged gate entries.

## WAS THAT CHECKED
Yes, for internal receipt consistency: the artifact logs all three upstream gate checks in `gates_evaluated` with expected and actual values and pass/fail booleans, and the two failures match `gate_check_summary`, `blocked_diagnostic_contract`, and the top-level failure fields. Because execution was halted before running (`duration_s` is `0.0`), no experimental evaluation, oracle check, held-out split, or baseline comparison occurred or was claimed.

## EVIDENCE
- `schema`: `"blocked_gate_check_v1"`
- `status`: `"blocked"`
- `honest_verdict`: `"blocked_gate_check_failed"`
- `blocked_at_layer`: `"conductor_pre_gate"`
- `duration_s`: `0.0`
- `title`: `"Exp9638: Collect complete frozen Qwen3.8-27B logit shard A (qids 0:100)"`
- `gate_check_summary`: `"gate-unsat(final): 2 of 3 gate(s) failed; first failure: exp9637-logit-runtime.logit_runtime_ready_score (actual=0 == expected=1)"`
- `gates_evaluated` entries: `"source_ready_score"` (`expected` `1`, `actual` `1`, `passed` `true`), `"logit_runtime_ready_score"` (`expected` `1`, `actual` `0`, `passed` `false`), `"shard_feasible_score"` (`expected` `1`, `actual` `0`, `passed` `false`)

## RECOMMENDATION
KEEP

## experiment_9639_logits_b.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
No comparative, methodological, or scientific claim is made; this is a pre-gate failure receipt for a logit-collection job that did not execute. Its only operational record—that execution was blocked because 2 of 3 upstream prerequisite gates failed—would be refuted if `gates_evaluated` showed all gates passing or contradicted the top-level failure fields, or if the upstream artifact at `failed_evidence_path` actually held different values (which this artifact does not include beyond its path and SHA-256 hash).

## WAS THAT CHECKED
Yes, for internal consistency within the artifact: `gates_evaluated` records 3 checks, 1 passing (`source_ready_score`: `actual` 1 vs `expected` 1) and 2 failing (`logit_runtime_ready_score` and `shard_feasible_score`: `actual` 0 vs `expected` 1), matching `gate_check_summary`, `blocked_diagnostic_contract`, and `honest_verdict`. No model run, shard collection, or comparator evaluation occurred (`duration_s` is `0.0`), and the artifact lacks the upstream artifact payload itself to independently re-verify the recorded gate values.

## EVIDENCE
- `schema`: `"blocked_gate_check_v1"`
- `status`: `"blocked"`
- `duration_s`: `0.0`
- `blocked_at_layer`: `"conductor_pre_gate"`
- `title`: `"Exp9639: Collect complete frozen Qwen3.8-27B logit shard B (qids 100:200)"`
- `honest_verdict`: `"blocked_gate_check_failed"`
- `gate_check_summary`: `"gate-unsat(final): 2 of 3 gate(s) failed; first failure: exp9637-logit-runtime.logit_runtime_ready_score (actual=0 == expected=1)"`
- `gates_evaluated`: `artifact_field` `"source_ready_score"` (`actual` `1`, `expected` `1`, `passed` `true`), `"logit_runtime_ready_score"` (`actual` `0`, `expected` `1`, `passed` `false`), `"shard_feasible_score"` (`actual` `0`, `expected` `1`, `passed` `false`)

## RECOMMENDATION
KEEP

## experiment_9640_logits_c.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a pre-gate execution receipt for a data-collection job, not an experimental or comparative claim, so there is no scientific hypothesis to refute. Treated strictly as a gate-check receipt, the blocked status would be refuted only if all upstream gates in `gates_evaluated` actually passed, or if the top-level failure summary disagreed with the recorded gate entries (or if upstream artifacts had different values than recorded, which cannot be checked from this receipt alone).

## WAS THAT CHECKED
Yes for internal receipt consistency: `gates_evaluated` explicitly records all 3 upstream gate checks with expected values, observed values, pass flags, and upstream artifact paths and SHA-256 digests, and 2 of 3 failed in agreement with the summary and diagnostic fields. No experimental evaluation was run because execution halted at the conductor pre-gate layer before shard collection began.

## EVIDENCE
- `"schema": "blocked_gate_check_v1"`
- `"status": "blocked"`
- `"blocked_at_layer": "conductor_pre_gate"`
- `"duration_s": 0.0`
- `"title": "Exp9640: Collect complete frozen Qwen3.8-27B logit shard C (qids 200:300)"`
- `"honest_verdict": "blocked_gate_check_failed"`
- `"gate_check_summary": "gate-unsat(final): 2 of 3 gate(s) failed; first failure: exp9637-logit-runtime.logit_runtime_ready_score (actual=0 == expected=1)"`
- `"failed_upstream": "exp9637-logit-runtime"`, `"failed_field": "logit_runtime_ready_score"`, `"failed_expected": 1`, `"failed_observed": 0`
- `"gates_evaluated"` entry 1: `"artifact_field": "source_ready_score"`, `"expected": 1`, `"actual": 1`, `"passed": true`
- `"gates_evaluated"` entry 2: `"artifact_field": "logit_runtime_ready_score"`, `"expected": 1`, `"actual": 0`, `"passed": false`
- `"gates_evaluated"` entry 3: `"artifact_field": "shard_feasible_score"`, `"expected": 1`, `"actual": 0`, `"passed": false`

## RECOMMENDATION
KEEP

## experiment_9645_complete_cost.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
No experimental or comparative claim is made; this is a pre-gate receipt recording that Exp9645 did not execute. The only factual assertion in the receipt is that the upstream gate failed (`exp9637-logit-runtime.logit_runtime_ready_score == 1` observed as `0`), which would be refuted only if the referenced upstream artifact at `/home/ianblenke/github.com/ianblenke/carnot/results/experiment_9637_v815_logit_runtime.json` actually contained `logit_runtime_ready_score` equal to `1` or did not match the recorded SHA-256 digest.

## WAS THAT CHECKED
No experimental claim was tested because execution was halted before starting at the pre-gate layer (`duration_s` is `0.0`). The receipt records the single evaluated gate and hashes the upstream evidence file, while the upstream artifact contents themselves are external to this receipt and are not included here.

## EVIDENCE
- `"schema": "blocked_gate_check_v1"`
- `"status": "blocked"`
- `"honest_verdict": "blocked_gate_check_failed"`
- `"duration_s": 0.0`
- `"blocked_at_layer": "conductor_pre_gate"`
- `"gate_check_summary": "gate-unsat(final): 1 of 1 gate(s) failed; first failure: exp9637-logit-runtime.logit_runtime_ready_score (actual=0 == expected=1)"`
- `"passed": false`

## RECOMMENDATION
KEEP

## experiment_9646_v815_capstone.json

**CLAIM_OVERSTATED**

## VERDICT
CLAIM_OVERSTATED

## THE HEADLINE CLAIM
Experiment 9646 reports a positive milestone reconciliation outcome via the verdict token `complete_positive_v815_reconciliation` (per the mechanical pre-pass) on the basis of administrative accounting, compactness, zero-independence, and narrow current-script validation gates.

## WHAT WOULD REFUTE IT
A genuine positive result for v815 would be refuted by: (1) blocked or failing scientific/empirical evaluations across the runtime, collection, static, learning, audit, conformal-risk, CA-OCRC, CRC, and CES branches; (2) failure to beat cheap comparator baselines (`mean_entropy`, `max_entropy`, `probability_length_error_probability`) or failure on held-out/independent data (`independent_generalization_score` or held-out Victris matches); or (3) failure of owned regression/health test suites (`historical_capstone` and `repository_suite`). Even on purely administrative/engineering reconciliation grounds, the artifact lacks the full 16-row `gate_check_summary` (13 entries elided) and the truncated post-`historical_summary` sections (current v815 per-task outcomes and current validation check receipts), and it excludes the failing owned `health_run` suites from gating.

## WAS THAT CHECKED
No for any scientific, generalization, or comparative claim, and structurally prevented from refuting the `complete_positive` verdict token even where checks ran. First, no model inference or empirical scoring was executed (`current_llm_invocations: 0`, `generated_tokens: 0`, `MODEL_SPECS: []`); all branches in `ca_ocrc_summary`, `ces_summary` (including all three comparator contrasts), `conformal_risk_summary`, and `crc_feasibility_summary` have `denominator: 0` and are `blocked` or `unmeasured`, 8 of 14 milestone tasks were skipped, `current_science_paper_ready` is `false`, and `continuation_decisions` marks `runtime`, `collection`, `static`, `learning`, `audit`, and `cost` as `terminal_blocked` or `terminal_blocked_unmeasured` and `victris` as `offline_qualified_heldout_blocked`. Second, `acceptance_gates` is built so that missing science and zero generalization cannot fail the gate: `acceptance_gates.independence` literally sets `independent_generalization_score=0` as a passing condition, `acceptance_gates.accounting` explicitly permits missing science, and `acceptance_gates.validation` states that health outcomes never alter readiness. Third, the two owned test suites that *were* executed in `health_run` (`historical_capstone` and `repository_suite`) both timed out and failed (`actual_exit: -9`, `passed: []`), yet `health_run.affects_gate` is `false`, preventing those failures from blocking the verdict. Downstream aggregation reads the `complete_positive` token (`complete_positive_v815_reconciliation`), not the prose hedges in `claim_scope.allowed_claims`; by the repo's own convention visible in `historical_summary` (`complete_null_v787_conformal_risk_protocol`, `complete_null_v788_contract`, `complete_null_v789_contract`), a non-scientific administrative/protocol qualification should not carry a `complete_positive` verdict token.

## EVIDENCE
- `"MODEL_SPECS": []`, `"current_llm_invocations": 0`, `"generated_tokens": 0`, `"current_science_paper_ready": false`
- `"current_milestone_accounting"`: `"executed": 6`, `"skipped": 8`, `"scientific_success_inferred": false`
- `"claim_scope"`: `"exposure_scope": "exposed LPHB900/300 development panel"`, `"independent_generalization_score": 0`, `"fourteen authenticated administrative outcomes"`, `"qualified offline Victris v16 checks; no held-out match outcome"`, `"no independent scientific benefit or generalization claim"`
- `"acceptance_gates"`: `"condition": "independent_generalization_score=0"`, `"principle": "Missing science remains missing; no positive upstream gate applies."`, `"principle": "An exposed panel cannot establish independent benefit."`, `"principle": "Health outcomes and wall-clock telemetry never alter readiness."`
- `"ca_ocrc_summary"`, `"conformal_risk_summary"`, `"crc_feasibility_summary"`: `"status": "blocked"`, `"censor_reason": "missing_frozen_scientific_predictions"`, `"denominator": 0`, `"absolute_metric": null`
- `"ces_summary"`: `"complete_score": 0`, `"effective_independent_groups": 0`, `"secondary_signal_score": 0`, `"reference_status": "missing_file"`, `"status": "unmeasured"`, `"censor_reason": "missing_qualified_v815_predictions"`, `"passed": false`, `"denominator": 0` (across `"mean_entropy"`, `"max_entropy"`, `"probability_length_error_probability"`)
- `"continuation_decisions"`: `"disposition": "terminal_blocked"`, `"disposition": "terminal_blocked_unmeasured"`, `"disposition": "offline_qualified_heldout_blocked"`
- `"health_run"`: `"affects_gate": false`, `"failed"` containing `"historical_capstone"` and `"repository_suite"`, `"passed": []`, `"timeouts"` containing `"historical_capstone"` and `"repository_suite"`, `"actual_exit": -9`, `"normal_exit": false`, `"passed": false`, `"scope": "owned"`, `"timed_out": true`
- `"historical_summary"` prior non-scientific qualification verdicts: `"complete_null_v787_conformal_risk_protocol"`, `"complete_null_v788_contract"`, `"complete_null_v789_contract"`

## RECOMMENDATION
NARROW_CLAIM
