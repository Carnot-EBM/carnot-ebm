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
| CLAIM_OVERSTATED | 2 |
| NO_CLAIM | 5 |

## experiment_9639_logits_b.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a conductor pre-gate failure receipt for a data-collection job that never ran, so it makes no scientific or comparative claim to refute. Its only factual bookkeeping statement—that execution was blocked because 2 of 3 upstream gates failed—would be refuted if all rows in `gates_evaluated` had `passed: true` or if the top-level `failed_*` fields contradicted the first failing gate row.

## WAS THAT CHECKED
Yes, at the receipt-consistency level inside `gates_evaluated`. One gate passed (`exp9633-contract` / `source_ready_score`, `actual: 1` vs `expected: 1`) and two gates failed (`exp9637-logit-runtime` / `logit_runtime_ready_score` and `shard_feasible_score`, both `actual: 0` vs `expected: 1`), which matches `gate_check_summary`, `blocked_reason`, and the `failed_*` fields. Because the run stopped at `conductor_pre_gate` (`duration_s: 0.0`), no experimental collection, model evaluation, or comparator check was performed.

## EVIDENCE
- `"schema": "blocked_gate_check_v1"`
- `"status": "blocked"`
- `"honest_verdict": "blocked_gate_check_failed"`
- `"blocked_at_layer": "conductor_pre_gate"`
- `"duration_s": 0.0`
- `"title": "Exp9639: Collect complete frozen Qwen3.8-27B logit shard B (qids 100:200)"`
- `"gate_check_summary": "gate-unsat(final): 2 of 3 gate(s) failed; first failure: exp9637-logit-runtime.logit_runtime_ready_score (actual=0 == expected=1)"`
- `"gates_evaluated"` contains 1 entry with `"passed": true` (`"artifact_field": "source_ready_score"`, `"actual": 1`, `"expected": 1`) and 2 entries with `"passed": false` (`"artifact_field": "logit_runtime_ready_score"` and `"artifact_field": "shard_feasible_score"`, each with `"actual": 0`, `"expected": 1`)

## RECOMMENDATION
KEEP

## experiment_9640_logits_c.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This artifact makes no empirical or comparative claim; it is a pre-gate execution receipt recording that logit-shard collection (`Exp9640`) was blocked before running. Its status record would be contradicted only if all entries in `gates_evaluated` had `passed` equal to `true` while reporting `blocked_gate_check_failed`, or if the reported failure count, `failed_upstream`, `failed_field`, or `failed_observed` disagreed with `gates_evaluated`.

## WAS THAT CHECKED
Yes, against the artifact's own gate records. All three entries in `gates_evaluated` were checked against `gate_check_summary` and `blocked_diagnostic_contract`: 1 of 3 passed (`source_ready_score`) and 2 of 3 failed (`logit_runtime_ready_score` and `shard_feasible_score`), with the first failure matching the top-level diagnostic fields. Because execution halted at `conductor_pre_gate` (`duration_s` is `0.0`), no experimental run, comparator arm, or held-out evaluation exists to check.

## EVIDENCE
- `schema`: `blocked_gate_check_v1`
- `status`: `blocked`
- `honest_verdict`: `blocked_gate_check_failed`
- `blocked_at_layer`: `conductor_pre_gate`
- `duration_s`: `0.0`
- `gate_check_summary`: `gate-unsat(final): 2 of 3 gate(s) failed; first failure: exp9637-logit-runtime.logit_runtime_ready_score (actual=0 == expected=1)`
- `gates_evaluated` records `source_ready_score` (`passed`: `true`, `actual`: `1`, `expected`: `1`), `logit_runtime_ready_score` (`passed`: `false`, `actual`: `0`, `expected`: `1`), and `shard_feasible_score` (`passed`: `false`, `actual`: `0`, `expected`: `1`).

## RECOMMENDATION
KEEP

## experiment_9645_complete_cost.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
No empirical or comparative claim is made; the artifact is solely a pre-gate receipt recording that Experiment 9645 did not run because an upstream precondition failed. The receipt itself would be refuted only if the recorded gate had actually passed (`actual` equal to `expected` or `passed` true) or if the artifact claimed an experimental outcome despite halting before execution.

## WAS THAT CHECKED
Yes, at the gate-receipt level: `gates_evaluated` shows 1 of 1 upstream gates evaluated and failed (`actual` 0 vs `expected` 1 under `==`, `passed` false), matching `blocked_diagnostic_contract` and `duration_s` 0.0. None of the measurements or comparisons described in `title` were executed or checked because the run was halted at `conductor_pre_gate`.

## EVIDENCE
- `schema`: `"blocked_gate_check_v1"`
- `status`: `"blocked"`
- `honest_verdict`: `"blocked_gate_check_failed"`
- `blocked_at_layer`: `"conductor_pre_gate"`
- `duration_s`: `0.0`
- `gate_check_summary`: `"gate-unsat(final): 1 of 1 gate(s) failed; first failure: exp9637-logit-runtime.logit_runtime_ready_score (actual=0 == expected=1)"`
- `gates_evaluated`: `upstream` `"exp9637-logit-runtime"`, `artifact_field` `"logit_runtime_ready_score"`, `op` `"=="`, `expected` `1`, `actual` `0`, `passed` `false`

## RECOMMENDATION
KEEP

## experiment_9646_v815_capstone.json

**CLAIM_OVERSTATED**

## VERDICT
CLAIM_OVERSTATED

## THE HEADLINE CLAIM
Milestone v815 capstone reconciliation achieves a `complete_positive_v815_reconciliation` verdict despite performing zero model inference, recording zero evaluated units across all scientific branches, and excluding two failing owned health test suites from readiness.

## WHAT WOULD REFUTE IT
Any of the following observations refutes a `complete_positive` verdict as consumed by downstream aggregation:
1. All scientific and evaluation branches (`runtime`, `collection`, `static`, `learning`, `audit`, `cost`, `ca_ocrc_summary`, `conformal_risk_summary`, `crc_feasibility_summary`, and `ces_summary`) remain blocked or unmeasured with zero evaluated predictions (`denominator: 0`), zero LLM invocations, `current_science_paper_ready: false`, and `independent_generalization_score: 0`, while `victris` has no held-out match outcome.
2. Even on the narrowed administrative/validation claim ("all current checks and 100 percent owned statements with zero exclusions"), owned repository/capstone test suites fail or time out instead of passing.
3. The acceptance gates themselves are defined so a completely blocked milestone cannot fail them—requiring `independent_generalization_score=0`, allowing all science to be missing, and marking failing health runs as non-gating (`affects_gate: false`).
4. The artifact also lacks any frozen scientific predictions, any held-out generalization measurement, any non-null comparator contrast (`mean_entropy`, `max_entropy`, `probability_length_error_probability`), and (in the truncated excerpt) the full `gate_check_summary` (13 entries elided) and v815 14-outcome table.

## WAS THAT CHECKED
No scientific hypothesis or comparator contrast had a real chance to fail because no inference or prediction evaluation ran: `current_llm_invocations` is `0`, `generated_tokens` is `0`, `MODEL_SPECS` is empty, 8 of 14 milestone tasks were skipped, and every branch in `ca_ocrc_summary`, `conformal_risk_summary`, `crc_feasibility_summary`, and `ces_summary` is `blocked` or `unmeasured` with `denominator: 0` and `null` metrics. On the repository/capstone health checks, refutation actually occurred in `health_run`—both `"scope": "owned"` test suites (`historical_capstone` and `repository_suite`) timed out and failed (`exit_code: -9`, `passed: false`, `passed: []`)—but the artifact insulated the verdict by setting `affects_gate: false` and declaring that health outcomes never alter readiness. While the artifact's prose hedges (`claim_scope.allowed_claims`, `scientific_success_inferred: false`, `current_science_paper_ready: false`) acknowledge that no scientific benefit or held-out outcome was established, downstream aggregation reads the `complete_positive` verdict token (`complete_positive_v815_reconciliation`) rather than those hedges, whereas upstream qualification/contract artifacts in the same ledger (`exp9244`, `exp9255`, `exp9269`, `exp9270`) appropriately used `complete_null_*` tokens. The truncated excerpt also lacks the v815 outcome rows and 13 elided `gate_check_summary` entries, though the visible gates and blocked/failed sections already establish that a `complete_positive` verdict cannot be supported.

## EVIDENCE
- `acceptance_gates` / `accounting`: `"principle": "Missing science remains missing; no positive upstream gate applies."`
- `acceptance_gates` / `independence`: `"condition": "independent_generalization_score=0"` and `"principle": "An exposed panel cannot establish independent benefit."`
- `acceptance_gates` / `validation`: `"condition": "all current checks and 100 percent owned statements with zero exclusions"` and `"principle": "Health outcomes and wall-clock telemetry never alter readiness."`
- `claim_scope`: `"no independent scientific benefit or generalization claim"`, `"qualified offline Victris v16 checks; no held-out match outcome"`, `"exposure_scope": "exposed LPHB900/300 development panel"`, `"independent_generalization_score": 0`
- Execution and accounting fields: `"MODEL_SPECS": []`, `"current_llm_invocations": 0`, `"generated_tokens": 0`, `"current_science_paper_ready": false`, `"executed": 6`, `"skipped": 8`, `"scientific_success_inferred": false`
- `continuation_decisions`: `"runtime"` (`"disposition": "terminal_blocked"`), `"collection"` (`"disposition": "terminal_blocked"`), `"static"` (`"disposition": "terminal_blocked_unmeasured"`), `"learning"` (`"disposition": "terminal_blocked_unmeasured"`), `"audit"` (`"disposition": "terminal_blocked_unmeasured"`), `"cost"` (`"disposition": "terminal_blocked_unmeasured"`), `"victris"` (`"disposition": "offline_qualified_heldout_blocked"`)
- `ca_ocrc_summary`, `conformal_risk_summary`, `crc_feasibility_summary`: `"status": "blocked"`, `"censor_reason": "missing_frozen_scientific_predictions"`, `"denominator": 0`, `"absolute_metric": null`
- `ces_summary`: `"complete_score": 0`, `"effective_independent_groups": 0`, `"secondary_signal_score": 0`, `"reference_status": "missing_file"`, and in `ranking_bound_rows` (`"unit_id": "CES:mean_entropy"`, `"unit_id": "CES:max_entropy"`, `"unit_id": "CES:probability_length_error_probability"`): `"status": "unmeasured"`, `"censor_reason": "missing_qualified_v815_predictions"`, `"denominator": 0`, `"passed": false`, `"value": null`
- `health_run`: `"affects_gate": false`, `"failed": [` `"historical_capstone"`, `"repository_suite"` `]`, `"passed": []`, `"timeouts": [` `"historical_capstone"`, `"repository_suite"` `]`, and on both receipts: `"scope": "owned"`, `"exit_code": -9`, `"normal_exit": false`, `"passed": false`, `"timed_out": true`
- Contrast with upstream non-scientific qualification verdicts in the same artifact: `"honest_verdict": "complete_null_v787_conformal_risk_protocol"`, `"honest_verdict": "complete_null_v788_contract"`

## RECOMMENDATION
NARROW_CLAIM

## experiment_9647_v816_contract.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is an infrastructure and contract-qualification receipt artifact that explicitly makes no scientific, comparative, or model-performance claim. The only factual status it asserts—disqualification of the V816 execution contract—would be refuted if all required gating checks had actually passed while the artifact reported disqualification, or conversely if it reported contract readiness (`contract_ready_score` = 1) while a gating check failed. (It also lacks any comparative baseline, model evaluation, or derivation of `online_methods_ready_score`, and 37 `per_unit_rows` plus the tail of `preconditions_checked` are elided/truncated, none of which constitute a comparative claim.)

## WAS THAT CHECKED
Yes, for its operational receipt function: all 8 required gating checks in `gate_check_summary` were executed and logged in `gating_checks` and `current_work_receipts`. Because `direct_importers` timed out at the 1800s deadline with exit code `-9`, the artifact consistently set `gate_check_summary.complete` to `false`, `contract_ready_score` to `0`, and `honest_verdict` to `complete_disqualified_v816_contract`. Scientific or comparative controls were not checked because no comparative claim is made; the artifact also omits the elided `per_unit_rows` and any fields explaining `online_methods_ready_score`.

## EVIDENCE
- `"methodology_note": "Deterministic authority and execution-contract qualification; no scientific or model-performance claim."`
- `"MODEL_SPECS": []`
- `"inference_substrate": "cpu_deterministic_contract_v816"`
- `"inference_substrate_class": "no_model_load"`
- `"generated_tokens": 0`
- `"honest_verdict": "complete_disqualified_v816_contract"`
- `"contract_ready_score": 0`
- `"gate_check_summary"`: `"checked": 8`, `"passed": 7`, `"complete": false`
- `"name": "direct_importers"`, `"passed": false`, `"timed_out": true`, `"actual_exit": -9`, `"deadline_s": 1800`, `"duration_s": 1800.084202254`

## RECOMMENDATION
KEEP

## experiment_9648_qwen35_chunk_parity_diagnosis.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This artifact is a pre-gate block receipt rather than an experimental result, so it makes no empirical or comparative claim about the diagnostic task named in `title`. The only falsifiable operational record it makes—that the run was blocked because an upstream gate failed—would be refuted if `gates_evaluated` showed all three gates passing or `contract_ready_score` equal to `1`. The artifact contains no experimental measurements, ablation rows, or CPU reference comparisons because the experiment never ran.

## WAS THAT CHECKED
Yes for the gate receipt itself: `gates_evaluated` lists all three evaluated checks against `exp9647-contract`, showing `contract_ready_score` failed (`actual` `0` vs `expected` `1`, `passed` `false`) while `source_ready_score` and `v815_validation_retained_score` passed (`1 == 1`), matching `gate_check_summary` and `blocked_diagnostic_contract`. No experimental hypothesis was checked because execution stopped at `conductor_pre_gate` with `duration_s` `0.0`.

## EVIDENCE
- `"schema": "blocked_gate_check_v1"`
- `"status": "blocked"`
- `"duration_s": 0.0`
- `"honest_verdict": "blocked_gate_check_failed"`
- `"blocked_at_layer": "conductor_pre_gate"`
- `"gate_check_summary": "gate-unsat(final): 1 of 3 gate(s) failed; first failure: exp9647-contract.contract_ready_score (actual=0 == expected=1)"`
- `"artifact_field": "contract_ready_score"`, `"expected": 1`, `"actual": 0`, `"passed": false`

## RECOMMENDATION
KEEP

## experiment_9649_v816_victris_pace_recursive_conformal.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
Experiment 9649 records an honest null for live Victris v17 scientific effect because the arena simulator is absent, while reporting passing synthetic methods diagnostics, fixture Elo calculations, and sub-1000ms tick latency under its current-milestone validation gate.

## WHAT WOULD REFUTE IT
The honest-null headline would be refuted if the artifact reported a positive scientific verdict or live-generalization gain despite zero live matches and no installed simulator, or if live `arena_sim` matches had run and contradicted the null. The scoped synthetic-diagnostics and gate claim would be refuted if: (a) `binomial_thinned_beta` empirical `mean_prefix_coverage` violated its `[prefix_lower_bound, prefix_upper_bound]` bounds beyond `monte_carlo_tolerance`, (b) `weak_survivor_reuse_negative_control` failed to exhibit under-coverage below `nominal_prefix` (`0.25`), (c) `pace_proactive_rows` claimed required improvement despite tying under `stable` (`rmse_delta == 0.0`), (d) any `abstention_policy_rows` zone check, `validation.checks` step, or `cold_replay` failed, (e) `max_tick_ms` exceeded the 1000ms reply budget, or (f) the unauthenticated abstention citation (`2502.03159`) were presented as verified rather than disclosed. Because this is a null synthetic-only run, the artifact lacks live `arena_sim` held-out matches against real opponent rivals, neural model forward passes, and completed runs of the broader repository pytest suites (`older_victris_health` and `repository_python_health`).

## WAS THAT CHECKED
Yes. Simulator preconditions and zero-match accounting were checked in `preconditions_checked`, `simulator_receipt`, `heldout_matches_played`, `model_invocation_counts`, and `sample_size_budget`, directly backing the null verdict. The synthetic diagnostics were checked in `pace_proactive_rows` (paired proactive vs. reactive comparison across `stable`, `abrupt`, and `gradual` with improvement explicitly not required), `recursive_selection_rows` (3 stages each of `fresh_fold` and `binomial_thinned_beta` plus the `weak_survivor_reuse_negative_control`), `abstention_policy_rows` paired with `research_reference_audit` (which flags the `2502.03159` citation mismatch), `tick_latency_measurements`, `validation.checks`, and `validation.cold_replay`. Live match evaluation against real opponent baselines was not run because `arena_sim` is missing, and the two non-gating `health_run` suites timed out at 300s (excluded under `gate_policy: "current_milestone_only_v1"` with `affects_gate: false`).

## EVIDENCE
- `honest_verdict`: `complete_null_victris_v17_pace_recursive_conformal`
- `scientific_effect_measured`: `false`
- `claim_scope`: `Synthetic methods diagnostics and fixture Elo only; no live matches, neural training or arbitrary-shift guarantee.`
- `arena_sim_installed`: `false`, `wheel_observed`: `missing_file`, `heldout_matches_played`: `0`, `effective_independent_groups`: `0`
- `pace_proactive_rows` `claim`: `paired synthetic comparison; improvement is measured, not required`; `rmse_delta`: `0.0`, `-0.019677369688159023`, `-0.035161523189064445`
- `recursive_selection_rows` `kind`: `binomial_thinned_beta` (`passed`: `true` across stages `1`, `2`, `3`) and `weak_survivor_reuse_negative_control` (`actual_coverage`: `0.24390243902439024`, `nominal_prefix`: `0.25`, `passed`: `true`)
- `research_reference_audit` `status`: `citation_mismatch` and `abstention_policy_rows` `evidence_scope`: `local_boundary_diagnostic_citation_mismatch`
- `conformal_elo_rows` `evidence_scope`: `synthetic_tactical_fixture_not_arena_sim`
- `tick_latency_measurements` `max_tick_ms`: `5.61567`
- `required_checks_passed`: `true`, `gate_policy`: `current_milestone_only_v1`, `health_run` `affects_gate`: `false` (`timed_out`: `true` on `older_victris_health` and `repository_python_health`)

## RECOMMENDATION
KEEP

## experiment_9659_v816_capstone.json

**CLAIM_OVERSTATED**

## VERDICT
CLAIM_OVERSTATED

## THE HEADLINE CLAIM
Milestone v816 capstone reconciliation (`experiment_9659`) achieves a `complete_positive` verdict (`complete_positive_v816_reconciliation`) on the basis of authenticated administrative reconciliation and offline checks, despite zero scientific measurements and blocked downstream branches.

## WHAT WOULD REFUTE IT
For a `complete_positive` milestone verdict (consumed by downstream aggregation as a positive verdict class, just as v815 is classified `positive` in `compact_table_references.preserved_v815_outcomes`), refutation would occur if (a) the milestone's scientific and evaluation branches were blocked, unmeasured, or skipped rather than delivering positive empirical outcomes, (b) repository or historical regression test suites failed, or (c) any of the 13 ordered contract/outcome checks, current-check validation suites, or offline Victris checks failed. Under this artifact's `acceptance_gates`, refutations (a) and (b) are defined out of the gate by construction—missing science cannot fail the verdict ("no positive upstream gate applies", and `independent_generalization_score=0` is treated as a passing gate condition), and failing health suites cannot fail the verdict (`health_run.affects_gate` is `false`). The artifact also lacks any measured empirical comparator rows (every CES, conformal, CA-OCRC, and CRC branch has `denominator: 0`) and lacks held-out Victris match outcomes.

## WAS THAT CHECKED
No—refutation of a `complete_positive` verdict was prevented by construction, and the checks that did run show a blocked milestone and failing health suites. Every scientific branch in `continuation_decisions` (`runtime`, `collection`, `static`, `learning`, `audit`, `cost`), `ca_ocrc_summary`, `ces_summary`, `conformal_abstention_summary`, `conformal_risk_summary`, and `crc_feasibility_summary` is `blocked`, `terminal_blocked`, `terminal_blocked_unmeasured`, or `unmeasured` with `denominator: 0`; 10 of 13 milestone tasks were skipped (`current_milestone_accounting`); Victris is `offline_qualified_heldout_blocked`; and both suites in `health_run` (`historical_capstone` and `repository_suite`) timed out and failed (`exit_code: -9`, `passed: []`) yet were excluded via `affects_gate: false`. Additionally, only 3 of 16 entries in `gate_check_summary` (manifest metadata checks on `v816-capstone-inputs.json`) are shown, and the JSON excerpt is truncated inside `historical_summary`, omitting the downstream keys containing the 13 ordered outcomes, current-check/coverage validation rows, and offline Victris v17 check rows; even assuming all omitted bookkeeping checks passed, bookkeeping alone cannot justify a `complete_positive` verdict token (contrast Exp9244 in the same artifact, which achieved `qualified: true` on CPU protocol checks and appropriately received `complete_null_v787_conformal_risk_protocol` with `verdict_class: "null"`).

## EVIDENCE
- `acceptance_gates` excludes both missing science and failing health checks from gating: `Missing science remains missing; no positive upstream gate applies.`, `independent_generalization_score=0`, `Health outcomes and wall-clock telemetry never alter readiness.`
- `claim_scope` hedges away all scientific benefit while the verdict token remains positive: `thirteen authenticated administrative outcomes`, `qualified offline Victris v17 checks; no held-out match outcome`, `no independent scientific benefit or generalization claim`
- Zero inference and 10 of 13 milestone tasks skipped: `MODEL_SPECS` (`[]`), `"current_llm_invocations": 0`, `"generated_tokens": 0`, `current_milestone_accounting` (`"executed": 3`, `"skipped": 10`, `"scientific_success_inferred": false`), `"current_science_paper_ready": false`
- All scientific/evaluation branches are blocked or unmeasured with zero denominator: `continuation_decisions` shows `terminal_blocked`, `terminal_blocked_unmeasured`, and `offline_qualified_heldout_blocked`; `ca_ocrc_summary`, `conformal_risk_summary`, and `crc_feasibility_summary` show `"status": "blocked"`, `"censor_reason": "missing_frozen_scientific_predictions"`, `"denominator": 0`; `conformal_abstention_summary` shows `"status": "blocked"`, `"censor_reason": "missing_qualified_v816_predictions"`, `"denominator": 0`; `ces_summary` shows `"status": "unmeasured"`, `"censor_reason": "missing_qualified_v816_predictions"`, `"passed": false`, `"complete_score": 0`, `"secondary_signal_score": 0`
- Repository and historical capstone test suites both failed by timeout and were excluded from the gate: `health_run` has `"affects_gate": false`, `"passed": []`, `historical_capstone` and `repository_suite` both with `"exit_code": -9`, `"timed_out": true`, `"passed": false`
- Downstream classification precedent and contrast within the same artifact: `preserved_v815_outcomes` carries `"verdict_class": "positive"`, whereas qualified CPU-only protocol Exp9244 carries `complete_null_v787_conformal_risk_protocol` and `"verdict_class": "null"`

## RECOMMENDATION
NARROW_CLAIM
