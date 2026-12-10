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
| NO_CLAIM | 5 |
| SKIPPED_ALREADY_FLAGGED | 2 |

## experiment_10047_v847_contract.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is an infrastructure contract-qualification and receipt artifact (`exp10047-contract`), not a scientific or comparative experiment; it explicitly disclaims scientific execution and runs no model inference or method comparison. Its operational qualification status (`contract_ready_score` = 1) would be refuted if any of the 10 required gating checks failed (non-zero exit or timeout), owned statement coverage fell below 100%, shared modules or `historical_contract_inputs` were modified, embedded YAML byte parity failed, or any SHA256 digest of the 17 retained upstream assets mismatched. If a downstream consumer mistakenly treated `verdict_class` = `"positive"` or `honest_verdict` = `"complete_positive_v847_contract"` as a scientific or performance claim, it would be unsupported because the artifact lacks any model run, benchmark evaluation, or baseline comparator (and its non-gating `cached_manifest_profile` actually measures slower cached than uncached reads, while its non-gating `health_run` timed out on both suites).

## WAS THAT CHECKED
Yes for the contract-qualification and receipt preconditions; not applicable for any comparative scientific claim because none is made. In `gate_check_summary`, all 10 required gating checks passed (with `owned_tests`, `ast_importers`, and `ruff_check` shown verbatim and 7 entries elided), `owned_statement_coverage` reports 100.0% across 3 owned files, `preconditions_checked` / `rows` verify policy, unmodified shared modules, and YAML SHA256 parity (3 entries shown, remaining entries elided), and `retained_assets` records SHA256 digests for upstream artifacts and sidecars. Non-gating diagnostics were also run and logged transparently with `affects_gate` set to `false`: `health_run` timed out (`exit_code` = -9) on `historical_e2e` and `repository_suite` under its 120s cap, and `cached_manifest_profile` verified `parsed_values_equal` = `true` without claiming a speedup. No model inference, held-out evaluation, or rival baseline check is present because `scientific_execution_claimed` is `false` and `MODEL_SPECS` is empty.

## EVIDENCE
- `"task_id": "exp10047-contract"`
- `"track": "infrastructure"`
- `"scientific_execution_claimed": false`
- `"contract_checked": true`
- `"MODEL_SPECS": []`
- `"inference_substrate": "no_model_load_v847_contract"`
- `"inference_substrate_class": "no_model_load"`
- `"target_model": "not_applicable_no_model_load"`
- `"generated_tokens": 0`
- `"label_access_count": 0`
- `"methodology": "SHA256 authority authentication, byte-exact queue parity, direct retained assets and deterministic cold reduction; no model inference."`
- `"honest_verdict": "complete_positive_v847_contract"`
- `"verdict_class": "positive"`
- `"contract_ready_score": 1`
- `"gate_policy": "current_milestone_only_v1"`
- `gate_check_summary`: `"checked": 10`, `"complete": true`, `"passed": 10`
- `owned_statement_coverage`: `"complete": true`, `"percent": 100.0`
- `"historical_contract_inputs_unmodified": true`
- `"verifier_is_oracle": false`
- `health_run`: `"affects_gate": false`, `"timeouts"`, `"historical_e2e"`, `"repository_suite"`, `"timed_out": true`, `"passed": false`
- `cached_manifest_profile`: `"affects_gate": false`, `"cached": 0.0028405380435287952`, `"uncached": 0.0015005702152848244`, `"parsed_values_equal": true`

## RECOMMENDATION
KEEP

## experiment_10048_v847_ai2science_cohort_authority.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a cohort-synthesis scaffolding receipt (`task_classification` = `"synthesis_only"`, `scientific_efficacy_measured` = `false`, `inference_substrate_class` = `"no_model_load"`) that aborted before sealing a cohort or running any model comparison. There is no comparative scientific claim to refute. Even its narrower operational status—that execution was blocked because source bytes differed from the approved digest—would only be refuted if all audited inputs in `per_unit_rows`/`rows` had identical expected and observed SHA-256 digests (`hash_matched` = `true`), or if the artifact reported a positive readiness score, sealed roster, or efficacy metric despite the failed authentication gate.

## WAS THAT CHECKED
Yes, for the operational block status: `per_unit_rows` and `rows` log `expected_sha256`, `observed_sha256`, and `hash_matched` for `"test"`, `"validation"`, and `"train"`. `"test"` and `"validation"` match, while `"train"` mismatches and sets `hash_matched` to `false`. Downstream cohort and evaluation fields (`item_count`, `unique_question_count`, `forward_passes`, `generated_tokens`, `ai2science_cohort_authority_ready_score`, `split_counts`, `public_roster_reference`, `evaluator_vault_reference`, `answer_len_auroc`, `question_len_auroc`) all remain zero, empty, or `null`, and `outside_checkout_cold_replay` is marked failed. No comparative arms, baselines, or model inference checks exist because no model or cohort evaluation was run. (Separately, no tokenizer verification row is listed in `per_unit_rows` and `target_model.reference` is empty, though `honest_verdict` specifically cites the source-byte digest mismatch shown on `"train"`.)

## EVIDENCE
- `task_classification`: `"synthesis_only"`
- `scientific_efficacy_measured`: `false`
- `inference_substrate_class`: `"no_model_load"`
- `verdict_class`: `"blocked"`
- `honest_verdict`: `"blocked: source bytes differ from the approved digest"`
- `authentication_error`: `"source/tokenizer authentication failed"`
- `ai2science_cohort_authority_ready_score`: `0`
- `item_count`: `0`, `forward_passes`: `0`, `generated_tokens`: `0`
- `per_unit_rows` / `rows` entry for `unit_id` `"train"`: `hash_matched` `false`, `expected_sha256` `"sha256:e488c1587ffdcfc8443f55c653488a95cd471c5790e0746c6bfe4cecf20962cb"`, `observed_sha256` `"sha256:e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb"`
- `outside_checkout_cold_replay`: `passed` `false`, `reason` `"Source authentication blocked sealing"`

## RECOMMENDATION
KEEP

## experiment_10049_v847_victris_bbcrc_bcea_blocklock.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
The artifact reports an honest null verdict on external arena strength (`complete_null_victris_v48_bbcrc_bcea_blocklock`), claiming only offline finite-controller qualification (BBCRC/BCEA/Blocklock behavior, synthetic conformal Elo calibration/evaluation, sub-1000ms CPU tick latency, and current-milestone validation gates) with no model load and no arena-strength evidence.

## WHAT WOULD REFUTE IT
The bounded offline qualification claim would be refuted by any of the following in the artifact's own data: (1) BBCRC or RBWA selecting a threshold whose reported risk exceeds `alpha` (0.2); (2) BCEA spending more than `budget_units` (2); (3) Blocklock failing to set `rollback: true` when `reduction_drift: true`; (4) `conformal_elo_summary` failing (`passed: false`) or leaking calibration data into evaluation via identical seeds; (5) `max_tick_ms` exceeding `external_reply_budget_ms` (1000.0); or (6) any current-milestone validation gate (`owned_pytest`, `cold_replay`, `adversarial`, `row_lint`, `strict_mypy`, `ruff`) exiting non-zero. The null classification would be overstated if the headline claimed arena strength, model-backed generalization, or BBCRC superiority over RBWA—none of which can be supported because the artifact lacks an installed arena simulator, held-out arena matches, a loaded model, and any non-trivial threshold separation between BBCRC and RBWA.

## WAS THAT CHECKED
Yes, for every part of the bounded offline qualification and null verdict:
- BBCRC/RBWA risk control was checked across thresholds 0.0 through 1.0000000000000002 in `bbcrc_controller_summary.final.rows`: thresholds <= 0.75 violate `alpha` (0.354 / 0.363 > 0.2), so both BBCRC and RBWA tie at threshold 1.0 (risk 0.167 <= 0.2) with `arena_validity_established: false`.
- BCEA budget compliance (`spent_units` of 0 or 2 against `budget_units: 2`) was checked in `bcea_controller_summary.trace` and `policy_controller_trace`.
- Blocklock drift detection and rollback (`rollback_count: 17`, with `reduction_drift: true` triggering `rollback: true`) were checked in `blocklock_guard_summary.trace`.
- Conformal Elo used distinct calibration and evaluation seeds (`10050` vs `10051`; `calibration_n: 1488`, `evaluation_n: 3072`) in `conformal_elo_summary`, passed (`passed: true`), and explicitly marked every row `offline_synthetic_not_arena_strength` (45 of 48 per-unit rows are elided, and `conformal_elo_summary` does not display its target coverage level directly).
- Tick latency (`max_tick_ms: 0.7316339761018753` vs `external_reply_budget_ms: 1000.0`) was checked in `tick_samples_ms`.
- All 8 current-milestone gates in `validation` exited with `exit_code: 0` and `timed_out: false`. Repo-wide `health_run` timed out and failed on older milestone tests (`test_v846_victris_10035.py`), but this is explicitly isolated via `affects_gate: false` and `gate_policy: "current_milestone_only_v1"` and does not contradict the null verdict.
- External arena strength and real-model performance were not checked (the artifact lacks an arena simulator, held-out matches, and a loaded model), and the verdict token properly records a `null` rather than claiming them.

## EVIDENCE
- `"honest_verdict": "complete_null_victris_v48_bbcrc_bcea_blocklock"`
- `"verdict_class": "null"`
- `"claim_scope": "offline finite-controller qualification; no external arena-strength evidence"`
- `"verifier_is_oracle": false`
- `"inference_substrate": "no_model_load_victris_v48"`
- `"target_model": "not_applicable_no_model_load"`
- `"arena_sim_installed": false`
- `"arena_strength_established": false`
- `"heldout_matches_played": 0`
- `"heldout_rows": []`
- `"limitations": "no model load; arena exchangeability unestablished; synthetic Elo is not arena strength; CPU rollback does not prove LLM determinism"`
- `"alpha": 0.2`, `"arena_validity_established": false`, `"bbcrc_threshold": 1.0`, `"rbwa_threshold": 1.0`, `"bbcrc_risk": 0.3541666666666667`, `"rbwa_risk": 0.3625541891145942`, `"bbcrc_risk": 0.16666666666666666`, `"rbwa_risk": 0.16666666666666666`
- `"budget_units": 2`, `"spent_units": 2`, `"spent_units": 0`
- `"rollback_count": 17`, `"reduction_drift": true`, `"rollback": true`, `"scope": "CPU move reductions only; no GPU or LLM determinism claim"`
- `"calibration_seed": 10050`, `"evaluation_seed": 10051`, `"calibration_n": 1488`, `"evaluation_n": 3072`, `"evidence_scope": "offline_synthetic_not_arena_strength"`, `"passed": true`
- `"external_1000ms_budget_passed": true`, `"external_reply_budget_ms": 1000.0`, `"max_tick_ms": 0.7316339761018753`
- `"gate_policy": "current_milestone_only_v1"`, `"affects_gate": false`, `"exit_code": 0`

## RECOMMENDATION
KEEP

## experiment_10050_v847_causal_factorial_pad_vs_batch.json

**SKIPPED_ALREADY_FLAGGED**

## experiment_10051_v847_codeagent_native_service_cost.json

**SKIPPED_ALREADY_FLAGGED**

## experiment_10052_ai2science_logits_a.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
There is no comparative or empirical claim to refute because the experiment never ran; this artifact is solely a pre-gate failure receipt. The receipt's own blocked status would only be refuted if `gates_evaluated` showed all upstream gates passing (`passed: true`), if `actual` matched `expected` on the cited failing gate, or if the upstream artifact at `failed_evidence_path` did not actually contain `0` for `ai2science_cohort_authority_ready_score`.

## WAS THAT CHECKED
Yes for internal receipt consistency: `gates_evaluated` records both gate checks (`exp10047-contract` passing with `1 == 1`, and `exp10048-ai2science-cohort-authority` failing with `0 == 1`), which matches `gate_check_summary`, `blocked_diagnostic_contract`, and `honest_verdict`. Independent verification of the upstream JSON file on disk is not included in this receipt beyond its path and sha256 digest.

## EVIDENCE
- `schema`: `"blocked_gate_check_v1"`
- `status`: `"blocked"`
- `honest_verdict`: `"blocked_gate_check_failed"`
- `blocked_at_layer`: `"conductor_pre_gate"`
- `duration_s`: `0.0`
- `gate_check_summary`: `"1 of 2 gate(s) failed; first failure: exp10048-ai2science-cohort-authority.ai2science_cohort_authority_ready_score (actual=0 == expected=1)"`
- `gates_evaluated` entry 1: `upstream` `"exp10047-contract"`, `artifact_field` `"v826_runtime_retained_score"`, `actual` `1`, `expected` `1`, `passed` `true`
- `gates_evaluated` entry 2: `upstream` `"exp10048-ai2science-cohort-authority"`, `artifact_field` `"ai2science_cohort_authority_ready_score"`, `actual` `0`, `expected` `1`, `passed` `false`

## RECOMMENDATION
KEEP

## experiment_10053_ai2science_logits_b.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a pre-gate scaffolding receipt recording that a logit-collection job was blocked before execution, so it makes no comparative or scientific claim. Its only factual operational record—that execution was blocked because one of two upstream gates failed—would be refuted if `gates_evaluated` showed all gates passing, if `failed_observed` equaled `failed_expected`, or if the referenced upstream artifact at `failed_evidence_path` actually contained `1` instead of `0`.

## WAS THAT CHECKED
Yes, at the level of internal receipt consistency in `gates_evaluated`, `blocked_diagnostic_contract`, and the top-level failure fields, which all agree that 1 of 2 gates failed (`exp10047-contract` passed with `1 == 1`; `exp10048-ai2science-cohort-authority` failed with `0` vs expected `1`). No experiment or comparative evaluation ran (`duration_s` is `0.0`), and the external upstream artifact file itself is not included here to independently verify against its hash.

## EVIDENCE
- `"schema": "blocked_gate_check_v1"`
- `"duration_s": 0.0`
- `"status": "blocked"`
- `"honest_verdict": "blocked_gate_check_failed"`
- `"blocked_at_layer": "conductor_pre_gate"`
- `"gate_check_summary": "1 of 2 gate(s) failed; first failure: exp10048-ai2science-cohort-authority.ai2science_cohort_authority_ready_score (actual=0 == expected=1)"`
- `"failed_upstream": "exp10048-ai2science-cohort-authority"`
- `"failed_field": "ai2science_cohort_authority_ready_score"`
- `"failed_expected": 1`
- `"failed_observed": 0`
- `"passed": true`
- `"passed": false`

## RECOMMENDATION
KEEP

## experiment_10060_v847_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is an administrative reconciliation receipt that makes no scientific or comparative claim (`no new scientific measurement`, `no scientific success inferred`). Its only factual assertion—that v847 upstream reconciliation is blocked while local owned administrative checks pass—would be refuted if all fourteen upstream producer slots were actually authenticated and unblocked, or if any owned gate check failed while reporting `reconciliation_ready_score` of 1. Any future scientific claim built on this milestone would require live model measurements against real baselines once upstream blocks and missing producers (experiments 10048 and 10050–10059) are resolved.

## WAS THAT CHECKED
Yes, for the administrative reconciliation status itself: upstream artifact presence, SHA256 digests, and producer identity fields were checked and recorded in `outcome_rows`, `identity_issues`, and the per-domain summary blocks (recording experiment 10048 as digest-blocked, 10050–10051 as disqualified, and 10052–10059 as missing/unauthenticated), and local owned checks were run in `gate_check_summary` and `publication_gate_snapshot`. No comparative evaluation, model inference, or baseline check was run because no model was loaded. Note that 11 entries of `outcome_rows` and 7 entries of `gate_check_summary` are elided, the two `health_run` pytest suites timed out (explicitly non-gating via `affects_gate`: false), and the JSON excerpt is truncated inside `sixteen_benchmark_synthesis_summary`.

## EVIDENCE
- `honest_verdict`: `"blocked_v847_upstream_reconciliation"`
- `claim_scope`: `"Administrative reconciliation only; no scientific success inferred."`
- `methodology`: `"SHA256-authenticated unconditional fourteen-slot reconciliation; no new scientific measurement. Current owned checks alone determine readiness. Missing outcomes stay unknown and external blocks stay blocked."`
- `inference_substrate`: `"no_model_load_v847_capstone"`
- `inference_substrate_class`: `"no_model_load"`
- `MODEL_SPECS`: `[]`
- `generated_tokens`: `0`
- `current_measurement`: `false`
- `scientific_success_inferred`: `false`
- `outcome_rows` (`experiment_id` `10048`): `disposition` `"blocked"`, `honest_verdict` `"blocked: source bytes differ from the approved digest"`
- `causal_factorial_4cell_summary` and `codeagent_native_cost_summary`: `disposition` `"disqualified"`, `measured_outcome_available` `false`
- `identity_issues` (`experiment_id` `10052` through `10059`): `producer_authenticated` `false`, `honest_verdict` `"blocked_missing_producer"`, `identity_basis` `"contract_slot_only_no_producer_identity"`
- `continuation_decisions` (`publication`): `"Administrative readiness does not establish scientific efficacy."`
- `health_run`: `affects_gate` `false`, `timed_out` `true`
- `reconciliation_ready_score`: `1`, `paper_ready`: `true`

## RECOMMENDATION
KEEP
