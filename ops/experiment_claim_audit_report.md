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

## experiment_9939_v839_contract.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
There is no comparative or empirical claim to refute; this is a milestone contract scaffolding and receipt artifact verifying retained-asset SHA256 hashes, queue byte parity, and owned lint/test/coverage checks with no model load or experimental arms. Treating its readiness receipt (`complete_positive_v839_contract`) strictly as a contract-gate status, it would be falsified if any gating check in `gating_checks` or precondition in `preconditions_checked` failed (non-zero exit, `passed: false`, hash mismatch, modified shared modules, or missing coverage), or if non-gating failures were misrepresented as passing. Note that the artifact lacks completed non-gating `health_run` suites (`historical_e2e` and `repository_suite` both timed out under the 120s cap) and elides 268 of 271 `rows` and 7 of 10 `gating_checks` in this summary view.

## WAS THAT CHECKED
Yes, for the contract-readiness receipts: `gate_check_summary` records 10 of 10 required gating checks completed and passed (`owned_tests`, `ast_importers`, and `ruff_check` are shown passing with `exit_code: 0`, and `owned_statement_coverage` is 100.0%), and `preconditions_checked` / `rows` record passing checks for `gate_policy`, `shared_modules_unmodified`, and `embedded_yaml_byte_parity` (with the remaining 268 rows and 7 gating checks elided in the snippet). The non-gating `health_run` checks (`historical_e2e`, `repository_suite`) were run and transparently logged as `timed_out: true` and `passed: false` under `affects_gate: false`. No model inference, oracle check, held-out generalization check, or rival-baseline comparison was performed because no empirical claim is made.

## EVIDENCE
- `"task_id": "exp9939-contract"`
- `"MODEL_SPECS": []`
- `"generated_tokens": 0`
- `"inference_substrate": "no_model_load_v839_contract"`
- `"target_model": "not_applicable_no_model_load"`
- `"methodology": "SHA256 authority authentication, byte-exact queue parity, direct retained assets and deterministic cold reduction; no model inference."`
- `"honest_verdict": "complete_positive_v839_contract"`
- `"contract_ready_score": 1`
- `"gate_policy": "current_milestone_only_v1"`
- `"gate_check_summary"`, `"checked": 10`, `"complete": true`, `"passed": 10`
- `"owned_statement_coverage"`, `"percent": 100.0`
- `"health_run"`, `"affects_gate": false`, `"historical_e2e"`, `"repository_suite"`, `"timed_out": true`, `"passed": false`
- `"cached_manifest_profile"`, `"affects_gate": false`, `"parsed_values_equal": true`
- `"verifier_is_oracle": false`

## RECOMMENDATION
KEEP

## experiment_9940_v839_mmlupro_cohort_authority.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a dataset-construction and cohort-sealing scaffolding/receipt artifact (`synthesis_only`, `no_model_load`) that runs no model inference, tests no method, and makes no comparative or generalization claim (and therefore lacks comparator arms, model predictions, or downstream evaluation metrics by design). If its readiness receipt were read as an operational attestation, it would be falsified by: imbalanced domain or binary-label counts across `TRAIN360`/`CAL240`/`TEST300`, a length-shortcut AUROC materially away from 0.5, nonzero prior-exposure overlap, token counts exceeding 500, evaluator labels materialized before the public role seal or leaked into the public roster, a failed cold replay, or failing owned tests/coverage gates.

## WAS THAT CHECKED
Yes, for the scaffolding/receipt invariants, and no comparative experiment was run or claimed. The artifact checks and reports:
- Split and class balance in `domain_balance_summary` and `split_counts` (240 + 300 + 360 = 900, exact 50/50 0/1 split per domain in every split).
- Length anti-shortcut AUROCs in `length_anti_shortcut_summary` (0.461–0.514 across all splits).
- Exposure filtering in `prior_exposure_overlap_count` (0) and `excluded_counts`.
- Token budget in `max_total_tokens` (478 <= 500) and `rows` (897 of 900 rows elided in this view).
- Seal ordering and label isolation via `roles_sealed_timestamp_ns` < `label_materialization_timestamp_ns`, `public_roster_contains_no_labels`, `evaluator_labels_unopened`, and `cold_replay_summary` (`vault_opened: false`, `passed: true`).
- Code gates in `gate_check_summary` (`owned_tests`, `ast_importer_check`, `ruff` passed; 8 additional entries elided) and `owned_statement_coverage` (`percent_covered: 100.0`). Note that `health_run` timed out on `older_e2e` and `health`, which is explicitly disclosed as non-gating (`affects_gate: false` under `current_milestone_only_v1`, with `observed_test_failures: []`).

## EVIDENCE
- `"task_classification": "synthesis_only"`
- `"inference_substrate": "no_model_load_v839_mmlupro_cohort"`
- `"inference_substrate_class": "no_model_load"`
- `"MODEL_SPECS": []`
- `"generated_tokens": 0`
- `"inference_invoked": false`
- `"inference_weights_loaded": false`
- `"role": "gguf_tokenizer_metadata_only"`
- `"vocab_only": true`
- `"honest_verdict": "complete_positive_v839_mmlupro_cohort_authority"`
- `"mmlupro_cohort_authority_ready_score": 1`
- `"verifier_is_oracle": false`
- `"item_count": 900`
- `"prior_exposure_overlap_count": 0`
- `"max_total_tokens": 478`
- `"public_roster_contains_no_labels": true`
- `"evaluator_labels_unopened": true`
- `"roles_sealed_timestamp_ns": 1983245660163869`
- `"label_materialization_timestamp_ns": 1983245661575372`
- `"answer_len_auroc": 0.4872493827160494`
- `"question_len_auroc": 0.4988444444444444`
- `"vault_opened": false`
- `"percent_covered": 100.0`

## RECOMMENDATION
KEEP

## experiment_9941_v839_victris_clift_crc_routing.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
This is an honest null verdict (`complete_null_victris_v40_clift_crc_routing`) reporting that Victris v40 passes bounded offline finite-controller qualification and latency checks without establishing external arena strength or model-backed performance gains.

## WHAT WOULD REFUTE IT
The bounded offline qualification claim would be refuted if any of the module qualification rows (`clift`, `crc_routing`, `filtration`, `touckan`, `conformal_elo_summary`, `per_unit_rows`, or `per_game_results`) reported `passed: false`, if `max_tick_ms` exceeded `external_reply_budget_ms` (`1000.0`), or if any owned milestone validation gate (`owned_pytest`, `strict_mypy`, `cold_replay`, `adversarial`, `row_lint`) failed with a non-zero exit code. The null verdict on external arena strength would be refuted (or exposed as overstated in the opposite direction) if the artifact claimed `complete_positive` or `arena_strength_established: true` despite lacking an installed arena simulator, model loads, and held-out external matches, or conversely if real held-out arena match rows contradicted the null. (Note: the artifact lacks an installed arena simulator, loaded models, held-out external matches, and a non-synthetic comparator arm—which is precisely why it cannot support a positive arena-strength claim and instead issues a null verdict.)

## WAS THAT CHECKED
Yes, for every claim actually made. Offline qualification was checked across `clift_verification_summary`, `conformal_elo_summary` (with distinct calibration and evaluation seeds/blocks across 780 synthetic Bradley-Terry pairs), `crc_routing_summary`, `filtration_attribution_summary`, and `touckan_calibration_summary`, plus `per_unit_rows` and `per_game_results`, all reporting `passed: true`. Tick latency was measured directly (`tick_samples_ms`, `max_tick_ms: 0.226926`) against `external_reply_budget_ms: 1000.0`, and all owned milestone validation gates exited `0` (with `verifier_is_oracle: false`). The broader repo `health_run` suites (`health_victris` and `health_python`) timed out, which is transparently recorded with `affects_gate: false` under `gate_policy: "current_milestone_only_v1"`. External arena strength, model-backed generalization, and held-out rival matches were not checked because `arena_sim_installed` is `false`, `heldout_matches_played` is `0`, and no model was loaded; the artifact honestly classifies the result as `null` rather than overclaiming beyond those checks.

## EVIDENCE
- `honest_verdict`: `"complete_null_victris_v40_clift_crc_routing"`
- `verdict_class`: `"null"`
- `claim_scope`: `"offline finite-controller qualification; synthetic self-play is not external arena strength"`
- `arena_sim_installed`: `false`
- `arena_strength_established`: `false`
- `heldout_matches_played`: `0`
- `heldout_rows`: `[]`
- `inference_substrate`: `"no_model_load_victris_v40"`
- `inference_substrate_class`: `"no_model_load"`
- `task_classification`: `"synthesis_only"`
- `limitations`: `"no model loads, natural-language span labels, external matches or demonstrated arena-strength gain"`
- `evidence_scope`: `"offline_synthetic_elo_not_arena_strength"` and `"frozen_offline_tactical_fixture_not_arena_game"`
- `calibration_n`: `1240`, `calibration_seed`: `15941`, `evaluation_n`: `2560`, `evaluation_seed`: `16941`
- `fixture_utility_mean`: `3.551968808637401`
- `external_1000ms_budget_passed`: `true`, `external_reply_budget_ms`: `1000.0`, `max_tick_ms`: `0.226926`
- `clift_verification_summary`, `conformal_elo_summary`, `crc_routing_summary`, `filtration_attribution_summary`, `touckan_calibration_summary`: `passed`: `true`
- `validation`: `"owned_pytest"`, `"strict_mypy"`, `"cold_replay"`, `"adversarial"`, `"row_lint"` all with `exit_code`: `0`
- `verifier_is_oracle`: `false`
- `gate_policy`: `"current_milestone_only_v1"`, `health_run` `affects_gate`: `false`, `timeouts`: `"health_victris"`, `"health_python"`

## RECOMMENDATION
KEEP

## experiment_9942_v839_mmlupro_logits_a.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
There is no comparative, causal, or performance claim to refute. This artifact is a single-shard teacher-forced logit/feature-collection receipt (`shard_id: "A"`) with zero generation, zero label access, and no model training or evaluation, and it explicitly records a disqualified status (`verdict_class: "disqualified"`, `mmlupro_logits_a_ready_score: 0`). A comparative claim about feature quality or model performance would require ground-truth labels, scored predictions, and a serious baseline/comparator arm, all of which this artifact lacks and does not claim to evaluate. To refute the operational receipt itself, one would need to show that the 300 collection items were not completed, that the 600 collection + 2 spot-check forwards did not execute on the stated frozen model, or that `spot_check_max_abs_logit_error=0.0` was a stub default rather than deterministic re-forwarding.

## WAS THAT CHECKED
No comparative claim was tested because none is made. The artifact checks and records its own non-comparative collection scope and disqualification in `methodology`, `label_access_count`, `generated_tokens`, `small_ebm_training`, `current_work_receipts`, `per_unit_rows`, `rows`, `honest_verdict`, `verdict_class`, `mmlupro_logits_a_ready_score`, and `verifier_check`. The artifact lacks ground-truth labels, comparator arms, and downstream evaluation metrics; additionally, 7 entries in `gate_check_summary` and 297 entries in `rows` / `per_unit_rows` are elided, and `verifier_check` failed (`exit_code: 1`) while raising an info flag noting that `spot_check_max_abs_logit_error=0.0` should be confirmed not to be a stub default.

## EVIDENCE
- `"honest_verdict": "complete_disqualified_v839_mmlupro_logits_a"`
- `"verdict_class": "disqualified"`
- `"mmlupro_logits_a_ready_score": 0`
- `"shard_id": "A"`
- `"item_count": 300`
- `"collection_forward_count": 600`
- `"spot_check_forward_count": 2`
- `"overall_live_forwards": 602`
- `"label_access_count": 0`
- `"generated_tokens": 0`
- `"inference_substrate_class": "model_load_no_generation"`
- `"small_ebm_training"` with `"performed": false`
- `"methodology"` states `"zero generation or label access"`
- `"verifier_is_oracle": false`
- `"spot_check_max_abs_logit_error": 0.0`
- `"verifier_check"` records `"passed": false`, `"exit_code": 1`, `"kind": "IMPLAUSIBLE_PERFECT"`, `"severity": "info"`, and `"detail": "spot_check_max_abs_logit_error=0.0 (exactly zero). Confirm this is not a stub default."`
- `"per_unit_rows"` and `"rows"` entries record `"status": "completed"` and `"absolute_metric": 1.0`

## RECOMMENDATION
KEEP

## experiment_9943_v839_mmlupro_logits_b.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a feature-collection shard and execution receipt artifact (Shard B dual-pass teacher-forcing forward passes on 300 MMLU-Pro items) making no comparative, modeling, or scientific performance claim; it also marks its own operational status as disqualified with a readiness score of 0. There is no positive or comparative headline claim to refute here. If this artifact were instead used to claim shard readiness or downstream scoring value, it would be refuted by failing gate/verifier checks (which already failed here), non-zero deterministic re-forward error, label leakage during collection, or failure to beat a serious baseline when the collected features are later evaluated against labels—none of which (labeled evaluation, training, or comparator arms) are present in this artifact.

## WAS THAT CHECKED
No comparative evaluation was checked because this artifact lacks labels, ground-truth scoring, model training, generation, and comparator arms by design (it is a collection-only shard). Operational execution and gate checks were run: deterministic re-forward checking (`spot_check_forward_count` = 2), runtime/GPU telemetry, `gate_check_summary` (with 7 entries elided), and `verifier_check` (which exited non-zero with `passed` = false on an `IMPLAUSIBLE_PERFECT` info flag for exact-zero logit error), and the artifact reflects that failure in its `disqualified` verdict and `0` readiness score.

## EVIDENCE
- `honest_verdict`: `"complete_disqualified_v839_mmlupro_logits_b"`
- `verdict_class`: `"disqualified"`
- `mmlupro_logits_b_ready_score`: `0`
- `shard_id`: `"B"`
- `item_count`: `300`
- `collection_forward_count`: `600`
- `spot_check_forward_count`: `2`
- `overall_live_forwards`: `602`
- `spot_check_max_abs_logit_error`: `0.0`
- `label_access_count`: `0`
- `generated_tokens`: `0`
- `inference_substrate_class`: `"model_load_no_generation"`
- `small_ebm_training` -> `performed`: `false`
- `verifier_is_oracle`: `false`
- `verifier_check` -> `passed`: `false`, `exit_code`: `1`, `max_severity`: `0`, `kind`: `"IMPLAUSIBLE_PERFECT"`, `severity`: `"info"`
- `per_unit_rows` / `rows`: `status`: `"completed"`, `absolute_metric`: `1.0`

## RECOMMENDATION
KEEP

## experiment_9944_v839_mmlupro_logits_c.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
There is no comparative, predictive, or generalization claim in this artifact to refute: it is a logit/feature-collection shard receipt that lacks labels, model/EBM training, comparator arms, and evaluation metrics, and explicitly records a disqualified readiness outcome. Treating it strictly as an operational receipt, its disqualified status would be contradicted only if the runtime configuration had been honored without override and all verification gates had passed.

## WAS THAT CHECKED
No comparative, held-out, or baseline evaluation was performed because this run only collects teacher-forcing forward-pass features with zero label access and makes no performance claim. Operational checks were run and recorded: a 2-forward deterministic re-forward check (`spot_check_forward_count`, `spot_check_max_abs_logit_error`), runtime configuration override recording (`runtime_overrides`), gate checks (`gate_check_summary`), and `verifier_check` (`scripts/adversarial_verify.py`), resulting in the recorded disqualified status and zero ready score.

## EVIDENCE
- `"honest_verdict": "complete_disqualified_v839_mmlupro_logits_c"`
- `"verdict_class": "disqualified"`
- `"mmlupro_logits_c_ready_score": 0`
- `"shard_id": "C"`, `"item_count": 300`, `"collection_forward_count": 600`, `"spot_check_forward_count": 2`, `"overall_live_forwards": 602`
- `"total_live_forwards_scope": "collection only; two spot validation forwards recorded separately"`
- `"label_access_count": 0`, `"generated_tokens": 0`, `"inference_substrate_class": "model_load_no_generation"`
- `"methodology"` contains `"zero generation or label access"`
- `"small_ebm_training"` contains `"performed": false`
- `"verifier_is_oracle": false`
- `"runtime_overrides"` contains `"n_ctx"`, `"requested": 512`, `"retained": 2048`
- `"verifier_check"` contains `"exit_code": 1`, `"passed": false`, `"spot_check_max_abs_logit_error=0.0 (exactly zero). Confirm this is not a stub default."`

## RECOMMENDATION
KEEP

## experiment_9945_mmlupro_admission.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
There is no scientific or comparative claim in this artifact; it is a pre-execution gate-failure receipt showing that Exp9945 never ran. Its sole operational statement (that the run was blocked because 3 of 4 upstream gates failed) would be refuted only if the entries in `gates_evaluated` showed all gates passing or contradicted `gate_check_summary` and the top-level failure fields.

## WAS THAT CHECKED
Yes, directly within the artifact's `gates_evaluated` array and `blocked_diagnostic_contract`. One upstream gate (`exp9940-mmlupro-cohort-authority`) passed with actual 1 == expected 1, while three (`exp9942-mmlupro-logits-a`, `exp9943-mmlupro-logits-b`, `exp9944-mmlupro-logits-c`) failed with actual 0 == expected 1, matching `gate_check_summary` and `failed_upstream`. Because execution stopped at the pre-gate layer before any data admission or feature computation occurred, comparative baselines, oracle checks, and held-out leakage checks do not apply.

## EVIDENCE
- `schema`: `blocked_gate_check_v1`
- `status`: `blocked`
- `honest_verdict`: `blocked_gate_check_failed`
- `duration_s`: `0.0`
- `blocked_at_layer`: `conductor_pre_gate`
- `gate_check_summary`: `gate-unsat(final): 3 of 4 gate(s) failed; first failure: exp9942-mmlupro-logits-a.mmlupro_logits_a_ready_score (actual=0 == expected=1)`
- `gates_evaluated`: `exp9940-mmlupro-cohort-authority` (`passed`: `true`, `reason`: `actual=1 == expected=1`), while `exp9942-mmlupro-logits-a`, `exp9943-mmlupro-logits-b`, and `exp9944-mmlupro-logits-c` each report `passed`: `false` and `reason`: `actual=0 == expected=1`

## RECOMMENDATION
KEEP

## experiment_9951_v839_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is an administrative reconciliation and verification receipt artifact making no scientific or comparative claim (no models are loaded, no baselines or methods are compared, and no empirical metrics are evaluated). Treated strictly as an operational receipt, its reconciliation status would be refuted by input authentication failures, producer identity mismatches, failing owned-code tests/lint/coverage checks, unmet G1-G4 publication gates, or silently promoting missing, disqualified, blocked, or null upstream slots into scientific wins. If a downstream consumer nevertheless misread the top-level positive verdict token or legacy FoVer `paper_ready` flag as a V839 scientific pass, that interpretation would be immediately refuted by the artifact's own record showing five missing upstream slots (9946-9950), three disqualified MMLU-Pro logit shards (9942-9944), a blocked admission slot (9945), a null Victris slot with zero heldout matches (9941), two timed-out repository health runs, and `current_science_paper_ready` set to false.

## WAS THAT CHECKED
Yes for the administrative receipt checks, and no scientific or comparative claim was tested because none is made. The artifact checked SHA-256 input authentication (`authentication_issues` empty across 9 hash validations), producer identity consistency (`identity_issues` empty), owned-code validation (`owned_tests`, `ast_importer_check`, `ruff`, and 100% statement coverage across 3 owned files, though 7 entries in `gate_check_summary` are elided in the excerpt), and external G1-G4 FoVer publication gates (`publication_gate_snapshot`). It explicitly preserved all missing upstream slots (`9946`-`9950` as `missing` with `null` science operands), disqualified shards (`9942`-`9944`), blocked admission (`9945`), and null Victris routing (`9941`), while recording that `health_run` checks (`historical_e2e` and `repository_health`) timed out (`exit_code: -9`) outside the owned-code gate (`affects_gate: false`). Note that 10 of 13 entries in `outcome_rows`, `per_unit_rows`, and `rows` are elided in this excerpt, and `mmlupro_cohort_and_shards_summary` reports top-level `disposition` as `passed` (from cohort authority 9940) while recording `admission_disposition` as `blocked` and all three shards as `disqualified`.

## EVIDENCE
- `"claim_scope": "Administrative reconciliation only; no scientific success inferred."`
- `"task_classification": "synthesis_only"`
- `"inference_substrate": "no_model_load_v839_capstone"`
- `"inference_substrate_class": "no_model_load"`
- `"target_model": "not_applicable_no_model_load"`
- `"MODEL_SPECS": []`
- `"operation": "authenticate_and_reconcile_twelve_upstream_slots"`
- `"forward_calls": 0`
- `"generated_tokens": 0`
- `"model_loads": 0`
- `"unit": "administrative outcome slots"`
- `"effective_independent_groups": 0`
- `"honest_verdict": "complete_positive_v839_reconciliation"`
- `"verdict_class": "positive"`
- `"reconciliation_ready_score": 1`
- `"current_science_paper_ready": false`
- `"scientific_success_inferred": false`
- `"authentication_issues": []`
- `"identity_issues": []`
- `"percent": 100.0`
- `"savings_claim": null`
- `"timing_is_gate": false`
- `"missing_upstream_slots"` with `9946`, `9947`, `9948`, `9949`, `9950`
- `"admission_disposition": "blocked"`
- `"zero_gpu_audit_ready": false`
- `"honest_verdict": "complete_disqualified_v839_mmlupro_logits_a"`
- `"honest_verdict": "complete_disqualified_v839_mmlupro_logits_b"`
- `"honest_verdict": "complete_disqualified_v839_mmlupro_logits_c"`
- `"honest_verdict": "complete_null_victris_v40_clift_crc_routing"`
- `"arena_strength_established": false`
- `"heldout_matches_played": 0`
- `"disposition": "missing"`
- `"paper_ready": true`
- `"unmet_gates": []`
- `"affects_gate": false`
- `"exit_code": -9`
- `"timed_out": true`

## RECOMMENDATION
KEEP
