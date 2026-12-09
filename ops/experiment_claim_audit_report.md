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
| NO_CLAIM | 4 |
| SKIPPED_ALREADY_FLAGGED | 3 |

## experiment_9993_v843_contract.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a milestone-entry scaffolding and contract-receipt artifact rather than a comparative empirical study, so there is no comparative method or generalization claim to refute. With respect to its own narrow operational receipt (that v843 contract preconditions, retained-asset SHA256 references, and owned validation gates passed), refutation would occur if any required check in `gating_checks` or `current_work_receipts` exited non-zero or timed out, if any precondition row in `preconditions_checked` or `per_unit_rows` had `passed: false` (such as a SHA256 mismatch, modified shared module, or queue byte-parity failure), if `owned_statement_coverage` reported missing statements, or if any disqualified/blocked diagnostic artifact (9961, 9966, 9990) were promoted to readiness authority. Because the artifact lacks model loading, benchmark datasets, and baseline/comparator arms, it would be misused if downstream aggregation treated its positive verdict token as an empirical performance claim.

## WAS THAT CHECKED
Yes for the contract and receipt checks: `gate_check_summary` records all 10 required owned gates (`owned_tests`, `ast_importers`, `ruff_check`, plus 7 elided receipts) as checked and passed; `owned_statement_coverage` checks all 3 owned contract files at 100.0% statement coverage; `preconditions_checked` / `per_unit_rows` / `rows` check gate policy, unmodified shared modules, and SHA256/byte parity (426–436 total entries, with 423–433 elided in this excerpt); `cached_manifest_profile` checks `parsed_values_equal: true` (non-gating); and `diagnostic_only` explicitly sets `readiness_authority: false` on experiments 9961, 9966, and 9990. The non-gating `health_run` (`affects_gate: false`) attempted `historical_e2e` and `repository_suite` under a 120s cap and both timed out (`exit_code: -9`, `passed: false`, `timed_out: true`), which is explicitly separated from the `current_milestone_only_v1` gate rather than hidden. Comparative model or baseline evaluations were not checked because this artifact performs no model inference and makes no comparative claim.

## EVIDENCE
- `"task_id": "exp9993-contract"`
- `"runner": "v843_read_only_contract_cpu"`
- `"methodology": "SHA256 authority authentication, byte-exact queue parity, direct retained assets and deterministic cold reduction; no model inference."`
- `"MODEL_SPECS": []`
- `"target_model": "not_applicable_no_model_load"`
- `"inference_substrate": "no_model_load_v843_contract"`
- `"inference_substrate_class": "no_model_load"`
- `"generated_tokens": 0`
- `"label_access_count": 0`
- `"verifier_is_oracle": false`
- `"honest_verdict": "complete_positive_v843_contract"`
- `"verdict_class": "positive"`
- `"gate_policy": "current_milestone_only_v1"`
- `"contract_ready_score": 1`
- `"historical_contract_inputs_unmodified": true`
- `"gate_check_summary"`, `"checked": 10`, `"complete": true`, `"passed": 10`
- `"owned_statement_coverage"`, `"percent": 100.0`
- `"cached_manifest_profile"`, `"affects_gate": false`, `"parsed_values_equal": true`
- `"health_run"`, `"affects_gate": false`, `"timeouts"`, `"historical_e2e"`, `"repository_suite"`, `"timed_out": true`, `"passed": false`
- `"diagnostic_only"`, `"readiness_authority": false`

## RECOMMENDATION
KEEP

## experiment_9994_v843_wiki_cohort_authority.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a cohort-construction and pre-registration scaffolding receipt, not an evaluation of any method or comparative scientific claim (no model weights are loaded, no inference is run, and the evaluator vault remains unopened). For the scaffolding receipt itself, readiness would be refuted by infeasible or imbalanced splits across `TRAIN360`/`CAL240`/`TEST300`, train-set leakage into `TEST300`, non-zero prior-exposure overlap against V823-V842 rosters, duplicate contexts, token counts exceeding 1024, an opened evaluator vault, or failure of owned gates or cold replay. Any future scientific claim built on this cohort would require running an actual model/method on the sealed splits and beating serious baselines—including a simple answer-length baseline, since the cohort's diagnostic answer-length AUROC is already ~0.605.

## WAS THAT CHECKED
No scientific or comparative hypothesis was tested, because this artifact only synthesizes and seals the benchmark cohort (`scientific_efficacy_measured` is `false` and `inference_substrate_class` is `"no_model_load"`). The scaffolding invariants were checked in the artifact: balanced 450/450 class counts across `TRAIN360`/`CAL240`/`TEST300`, 300/300 official-test membership in `TEST300` with 0 train rows, 0 prior-exposure overlap (after 11 shingle-overlap exclusions and 18,099 token-limit exclusions), 900 unique contexts, unopened evaluator vault, explicit disclosure that source annotations were read by the trusted sampler for stratification prior to vault sealing, passing `outside_checkout_cold_replay`, and passing owned tests/lint/coverage gates. Note that the artifact lacks full unelided listings for 8 of 11 `gate_check_summary` entries and 897 of 900 `rows`/`per_unit_rows`, and the non-gating `health_run` checks (`historical_e2e` and `repository_health`) timed out (`exit_code` -9) rather than passing.

## EVIDENCE
- `"task_classification": "synthesis_only"`
- `"scientific_efficacy_measured": false`
- `"inference_substrate_class": "no_model_load"`
- `"MODEL_SPECS": []`
- `"generated_tokens": 0`
- `"role": "gguf_tokenizer_metadata_only"`, `"vocab_only": true`, `"inference_invoked": false`, `"weights_loaded_for_inference": false`
- `"evaluator_vault_unopened": true`
- `"honest_verdict": "complete_positive_v843_wiki_cohort_authority"`, `"verdict_class": "positive"`, `"wiki_cohort_authority_ready_score": 1`
- `"cohort_size": 900`, `"unique_context_count": 900`, `"prior_exposure_overlap_count": 0`, `"train_in_test300_count": 0`, `"official_test_in_test300_count": 300`
- `"roles_sealed_before_label_access": true`, `"source_annotations_accessed_for_stratification": true`, `"roles_sealed_before_label_access_scope": "Evaluator vault creation/access only; trusted sampler reads source annotations for eligibility and balance"`
- `"name": "outside_checkout_cold_replay"`, `"passed": true`
- `"answer_len_auroc": 0.6047012345679013`, `"ctx_len_auroc": 0.5159728395061728`
- `"affects_gate": false`, `"historical_e2e"`, `"repository_health"`

## RECOMMENDATION
KEEP

## experiment_9995_v843_victris_pace_caci_cpv_smooth.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
The artifact records an honest null verdict (`complete_null_victris_v44_pace_caci_cpv_smooth`) establishing no external arena strength while qualifying the offline finite controller under synthetic conformal Elo coverage, reply-latency budget, and milestone validation checks.

## WHAT WOULD REFUTE IT
The headline null and scoped offline qualification claim would be refuted by any of the following in the artifact's own data: (1) a positive verdict token or `arena_strength_established: true` despite zero arena matches, no installed arena simulator, and no loaded model; (2) per-unit rows in `conformal_elo_summary.rows` failing coverage (`passed: false`) while the summary reports `passed: true`, or calibration and evaluation sharing the same seed/data; (3) `max_tick_ms` exceeding `external_reply_budget_ms` (1000.0 ms) while reporting `external_1000ms_budget_passed: true`; or (4) owned milestone validation gates (`owned_pytest`, `cold_replay`, `adversarial`, `row_lint`) exiting non-zero. Separately, establishing actual arena strength or rival superiority—which this artifact explicitly declines to claim—would require an installed arena simulator, non-zero held-out matches against a real rival bot, and verification of the unverified IID and exchangeability assumptions.

## WAS THAT CHECKED
Yes, for every part of the scoped null and offline qualification claim. The null verdict aligns with `arena_sim_installed: false`, `arena_strength_established: false`, `heldout_matches_played: 0`, `heldout_rows: []`, `MODEL_SPECS: []`, and `inference_substrate: "no_model_load_victris_v44"`. In `conformal_elo_summary`, calibration (`calibration_seed: 9996`, `calibration_n: 1364`) and evaluation (`evaluation_seed: 9997`, `evaluation_n: 2816`) use distinct seeds and traces, with non-trivial empirical coverage on the visible rows (`covered_n` of 56, 63, and 56 out of `evaluation_n: 64`, all `passed: true`) and explicit labeling as `offline_synthetic_not_arena_strength`; `policy_controller_trace` and `cpv_trajectory_summary` likewise record non-passing/unaccepted states (`accepted: false`, `threshold: null`) without inflating the verdict. Latency (`max_tick_ms: 0.5225019995123148` against `external_reply_budget_ms: 1000.0`) and all owned milestone validation gates (`owned_pytest`, `ruff`, `ruff_format`, `strict_mypy`, `spec_coverage`, `cold_replay`, `adversarial`, `row_lint`) were checked and exited `0` (repo-wide `health_run` checks timed out under `affects_gate: false` and `gate_policy: "current_milestone_only_v1"`). Although 41 of 44 rows and 21 of 24 trace entries are elided in this view, `row_lint` (`verdict_row_consistency_lint.py --strict`) and `adversarial_verify.py` checked the full candidate artifact and exited `0`. Live arena play against a rival baseline and empirical checks of the IID/exchangeability assumptions are absent and explicitly disclaimed by the artifact.

## EVIDENCE
- Verdict and scope: `"honest_verdict": "complete_null_victris_v44_pace_caci_cpv_smooth"`, `"verdict_class": "null"`, `"claim_scope": "offline finite-controller qualification; no external arena-strength evidence"`, `"task_classification": "synthesis_only"`, `"verifier_is_oracle": false`.
- Explicit null status and scope boundaries: `"arena_sim_installed": false`, `"arena_strength_established": false`, `"heldout_matches_played": 0`, `"heldout_rows": []`, `"inference_substrate": "no_model_load_victris_v44"`, `"target_model": "not_applicable_no_model_load"`, `"limitations": "no neural factuality or arena matches; IID trajectory and exchangeability assumptions unverified"`.
- Offline synthetic conformal Elo separation and rows: `"evidence_scope": "offline_synthetic_not_arena_strength"`, `"assumption": "IID future smoothed 64-match blocks; marginal per generation"`, `"calibration_n": 1364`, `"calibration_seed": 9996`, `"evaluation_n": 2816`, `"evaluation_seed": 9997`, `"passed": true`, `"covered_n": 56`, `"covered_n": 63`, `"evaluation_n": 64`.
- Controller trace and CPV bounds: `"scope": "training-grid LTT Bonferroni plus trajectory CRC; IID assumed, not arena certified"`, `"accepted": false`, `"threshold": null`, `"passed": false`.
- Latency budget and milestone gates: `"external_1000ms_budget_passed": true`, `"external_reply_budget_ms": 1000.0`, `"max_tick_ms": 0.5225019995123148`, `"gate_policy": "current_milestone_only_v1"`, `"affects_gate": false`, `"name": "owned_pytest"`, `"name": "cold_replay"`, `"name": "adversarial"`, `"name": "row_lint"`, `"exit_code": 0`.

## RECOMMENDATION
KEEP

## experiment_9996_v843_wiki_logits_a.json

**SKIPPED_ALREADY_FLAGGED**

## experiment_9997_v843_wiki_logits_b.json

**SKIPPED_ALREADY_FLAGGED**

## experiment_9998_v843_wiki_logits_c.json

**SKIPPED_ALREADY_FLAGGED**

## experiment_9999_wiki_admission.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a pre-gate failure receipt (`blocked_gate_check_v1`) for an experiment that never executed, so it makes no empirical or comparative claim. The only factual statement recorded is that upstream readiness gates failed before execution; that record would be contradicted if the entries in `gates_evaluated` all passed (`actual` matching `expected` and `passed: true`) while `honest_verdict` still reported `blocked_gate_check_failed`. No admission, recomputation, feature derivation, or comparative evaluation checks exist in the artifact because the run stopped before execution.

## WAS THAT CHECKED
Yes, for the gate receipt itself: `gates_evaluated` lists all four upstream gate checks (`exp9994-wiki-cohort-authority`, `exp9996-wiki-logits-a`, `exp9997-wiki-logits-b`, `exp9998-wiki-logits-c`), showing 1 passed (`actual`: 1, `expected`: 1) and 3 failed (`actual`: 0, `expected`: 1), consistent with `gate_check_summary`, `blocked_diagnostic_contract`, and `honest_verdict`. No scientific or downstream experimental checks were performed because execution was halted at `conductor_pre_gate` with `duration_s` of 0.0.

## EVIDENCE
- `"schema": "blocked_gate_check_v1"`
- `"status": "blocked"`
- `"honest_verdict": "blocked_gate_check_failed"`
- `"blocked_at_layer": "conductor_pre_gate"`
- `"duration_s": 0.0`
- `"gate_check_summary": "gate-unsat(final): 3 of 4 gate(s) failed; first failure: exp9996-wiki-logits-a.wiki_logits_a_ready_score (actual=0 == expected=1)"`
- `gates_evaluated`: `"upstream": "exp9994-wiki-cohort-authority"` with `"actual": 1`, `"expected": 1`, `"passed": true`; `"upstream": "exp9996-wiki-logits-a"`, `"upstream": "exp9997-wiki-logits-b"`, and `"upstream": "exp9998-wiki-logits-c"`, each with `"actual": 0`, `"expected": 1`, `"passed": false`

## RECOMMENDATION
KEEP

## experiment_10005_v843_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is an administrative reconciliation receipt that makes no comparative, efficacy, or generalization claim (`blocked` verdict, no model loaded, no new measurement). Its administrative status (`blocked_v843_upstream_reconciliation`) would only be contradicted if the upstream slots were actually present, authenticated, and passing without disqualifications or missing producers, or if the artifact promoted missing/disqualified slots into a positive scientific verdict. The artifact lacks new measurements, loaded models, or comparative baselines for the missing/disqualified v843 scientific experiments (9996-10004), and 10 of 13 entries in `outcome_rows` are elided in the summary view (with their dispositions reported in the per-domain summary objects).

## WAS THAT CHECKED
Yes, at the administrative reconciliation level. The artifact records SHA256 provenance and producer authentication across the milestone slots, marks shards 9996-9998 as disqualified and upstream experiments 9999-10004 as blocked or missing, keeps `scientific_success_inferred` false on every row and summary, and emits a `blocked` verdict class rather than a positive one. Owned validation checks (`owned_tests`, `ast_importer_check`, `ruff`, statement coverage) and the separate historical `publication_gate_snapshot` (`G1`-`G4` on `experiment_2850_fover_dual_condition_integrity_v4.json`) were executed and logged, while non-gating `health_run` timeouts (`historical_e2e`, `repository_health`) are reported transparently. Scientific comparative controls were not checked because no scientific claim is made.

## EVIDENCE
- `"claim_scope": "Administrative reconciliation only; no scientific success inferred."`
- `"honest_verdict": "blocked_v843_upstream_reconciliation"`
- `"verdict_class": "blocked"`
- `"task_classification": "synthesis_only"`
- `"inference_substrate": "no_model_load_v843_capstone"`
- `"MODEL_SPECS": []`
- `"generated_tokens": 0`
- `"methodology": "SHA256-authenticated unconditional thirteen-slot reconciliation; no new scientific measurement. Current owned checks alone determine readiness. Missing outcomes stay unknown and external blocks stay blocked."`
- `"scientific_success_inferred": false`
- `"current_measurement": false`
- `"disposition": "disqualified"`
- `"disposition": "missing"`
- `"disposition": "blocked"`
- `"honest_verdict": "blocked_missing_producer"`
- `"producer_authenticated": false`
- `"reconciliation_ready_score": 1`
- `"paper_ready": true`
- `"unmet_gates": []`

## RECOMMENDATION
KEEP
