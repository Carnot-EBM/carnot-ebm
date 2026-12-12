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

## experiment_10119_v852_victris_hallufield_cpr_funkanlite_fes.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
Victris v53 with the hallufield, cpr, funkanlite, and fes guards passes offline finite-controller qualification (synthetic conformal Elo coverage, 1000 ms reply budget, and owned tests/replay) while establishing a complete null with no arena-strength, model-inference, formal adaptive-risk, or hardware-speedup evidence.

## WHAT WOULD REFUTE IT
This honest-null and offline-qualification claim would be refuted by the artifact's own data if any of the claimed offline qualification checks failed (e.g., `conformal_elo_summary` failing empirical coverage on the evaluation split, controller tick latency exceeding 1000 ms, or owned tests/replay/lints exiting nonzero), or if the rows showed certified non-fallback actions, formal risk guarantees, held-out match victories, or positive hardware speedup claims contradicting the `complete_null` verdict. Establishing any positive claim beyond this null would require what the artifact lacks and explicitly disclaims: an installed arena simulator, non-zero held-out matches against serious rival controllers, loaded models producing token/attention traces, and measured hardware speedups.

## WAS THAT CHECKED
Yes, for the scoped null and offline-qualification claim. The artifact checks synthetic conformal Elo coverage on a distinct evaluation seed (10121 vs calibration seed 10120) across 53 archive versions (`conformal_elo_summary.rows` / `per_unit_rows`), checks per-tick latency against the 1000 ms budget (`tick_samples_ms` / `max_tick_ms`), logs per-turn guard outputs and fallback behavior (`policy_controller_trace` and the four guard summaries), and runs owned pytest, static checks, cold replay, and consistency lints (`validation` / `gate_check_summary`). External arena play, held-out evaluation matches, model inference, and hardware benchmarking were not run, and the broader repo `health_run` suites (`health_e2e` and `health_python`) timed out at 180 s with `affects_gate` set to false under the current-milestone gate policy; all of this is transparently recorded and aligns with the `complete_null` verdict.

## EVIDENCE
- `honest_verdict`: `"complete_null_victris_v53_hallufield_cpr_funkanlite_fes"`
- `claim_scope`: `"offline finite-controller qualification; no external arena-strength evidence"`
- `arena_sim_installed`: `false`; `arena_strength_established`: `false`; `heldout_matches_played`: `0`; `heldout_rows`: `[]`
- `inference_substrate`: `"no_model_load_victris_v53"`; `target_model`: `"not_applicable_no_model_load"`; `MODEL_SPECS`: `[]`; `generated_tokens`: `0`
- `limitations`: `"No model loads. Guards use local proxies. Adaptive risk has no formal guarantee. Elo is synthetic. Local hardware speedup claims are zero."`
- `conformal_elo_summary`: `evidence_scope`: `"offline_synthetic_not_arena_strength"`, `calibration_seed`: `10120`, `calibration_n`: `1643`, `evaluation_seed`: `10121`, `evaluation_n`: `3392`, `passed`: `true`; `rows` report `covered_n` of `63`, `64`, `52` out of `evaluation_n`: `64`, and `fixture_utility_mean`: `3.551968808637401`
- `policy_controller_trace`: `action_certified`: `false`, `fallback_used`: `true`, `v53_fallback_used`: `true`; `cpr` reports `accepted`: `false`, `formal_coverage_guarantee`: `false`, `threshold`: `null`; `compcrc` reports `formal_risk_guarantee`: `false`; `funkanlite` reports `local_hardware_speedup_claim`: `0`; `hallufield` reports `scope`: `"local candidate energies; no model token evidence"`; `fes` reports `scope`: `"local candidate spectrum; no model attention evidence"`
- `external_1000ms_budget_passed`: `true`; `external_reply_budget_ms`: `1000`; `max_tick_ms`: `1.956745982170105`
- `gate_policy`: `"current_milestone_only_v1"`; `gate_check_summary` includes `check`: `"owned_pytest"`, `passed`: `true`; `owned_statement_coverage` reports `percent`: `100.0`; `health_run` reports `affects_gate`: `false`, `failed` entries `"health_e2e_nonzero_exit"` and `"health_python_nonzero_exit"`, and `timeouts` entries `"health_e2e"` and `"health_python"`

## RECOMMENDATION
KEEP

## experiment_10120_v852_ragtruth_summary_rust_parity.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
An independent safe-Rust float64 CPU replay (`contrastive_energy_10120`) reproduces the Python reference's sealed decisions with exact agreement and float64 numerical parity across all 510 RAGTruth Summary items, 28 item heads, and 4 token heads without accessing TEST labels, while explicitly disclaiming efficacy, speedup, or formal Kani verification.

## WHAT WOULD REFUTE IT
Any decision mismatch (`decision_agreement_rate < 1.0` or `decision_agreement_exact: false`) on any of the 510 items or 28+4 heads; material numerical divergence beyond IEEE-754 float64 rounding across any of the 11 parity metrics in `parity_summary`; failure to compile, test, or execute the Rust binary; presence of `unsafe` blocks or panic operations; unauthorized opening of the TEST label vault (`test_label_access_count > 0` or `evaluator_vault_opened: true`); or evidence that the Rust arm echoed Python's output rather than computing independently. Note that the visible artifact lacks an explicit numeric parity tolerance field in the top-level summary (14 of 17 `gate_check_summary` entries are elided), and lacks a formal Kani proof or hardware speedup demonstration (both explicitly disclaimed).

## WAS THAT CHECKED
Yes. The artifact checked independent compilation and unit tests of the Rust binary (`gate_check_summary`: `cargo_build`, `cargo_test`), executed the compiled release binary (`native_receipt`: `native_score`) to produce a distinct Rust output file (`prediction_references.rust` vs `prediction_references.python`, with different SHA-256 hashes), and compared all 510 items, 28 item heads, and 4 token heads across 11 parity metrics (`parity_summary`, `rows`, `per_unit_rows`). Non-zero ULP-scale float64 differences (`2.22e-16` to `2.13e-14`) confirm independent arithmetic rather than output copying, while exact decision agreement (`1.0`) holds across all items and heads. Label-vault isolation (`evaluator_vault_opened`, `test_label_access_count`) and safe-Rust constraints (`unsafe_block_count`, `kani_discipline_summary`) were checked. Repository-wide `health_run` checks (`package_clippy` on `carnot-core` lib, `package_format`, and a timed-out `repository_health` pytest run) failed, but these are explicitly scoped outside the milestone parity gate (`affects_gate: false`) and do not contradict parity of the built and tested `contrastive_energy_10120` binary.

## EVIDENCE
- `"honest_verdict": "complete_positive_v852_ragtruth_summary_rust_parity"`
- `"verdict_class": "positive"`
- `"methodology": "All 510 Summary items use 28 item heads and four token heads. Independent Rust float64 math recomputes sealed decisions. Public CAL diagnostics supply loss operands. TEST labels stay closed. This replay does not establish efficacy, hardware speedup, or a formal Kani proof."`
- `"inference_substrate": "independent_python_and_safe_rust_float64_cpu_replay"`
- `"verifier_is_oracle": false`
- `"item_count": 510`, `"head_count": 28`, `"token_head_count": 4`
- `"decision_agreement_exact": true`, `"decision_agreement_rate": 1.0`
- `"max_abs_parity_diff_overall": 2.1316282072803006e-14`
- `"ecrc_slice_diff": 2.1316282072803006e-14`, `"bbcrc_bcea_diff": 2.220446049250313e-16`, `"tok_head_diff": 1.0658141036401503e-14`, `"scope_diff": 0.0`
- `"sha256": "sha256:f41c2dbd2822d79c4c107f67ef7d596f300183a4214da1591d053d86980bd3b6"` (Python predictions) vs `"sha256": "sha256:261b7112785f608a3d99703fdf6bf306ec04b01a32ef127f6c310bee45297d8e"` (Rust predictions)
- `"name": "native_score"`, `"exit_code": 0`, `"passed": true`
- `"name": "cargo_build"`, `"name": "cargo_test"`
- `"unsafe_block_count": 0`, `"panic_operations": 0`, `"formal_kani_proof": false`
- `"evaluator_vault_opened": false`, `"test_label_access_count": 0`
- `"timing_is_gate": false`, `"native_process_s": 1.1681836573407054`, `"python_batch_s": 0.937736411113292`
- `"gate_policy": "current_milestone_only_v1"`, `"affects_gate": false`

## RECOMMENDATION
KEEP

## experiment_10121_v852_ragtruth_qa_rust_parity.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
An independent safe-Rust float64 CPU replay binary achieves exact decision agreement and machine-precision numerical parity with the Python implementation across all 600 RAGTruth QA items, 29 item heads, 5 token heads, and CAL risk statistics, while explicitly disclaiming efficacy, hardware speedup, model loading, and formal Kani verification.

## WHAT WOULD REFUTE IT
Any decision disagreement between the Python and Rust replays on any of the 600 items or 29 item heads (`decision_agreement_exact` false); a numerical discrepancy exceeding float64 parity tolerance on any item head, token head, or CAL risk statistic (e.g., algorithmic error, threshold/tie-breaking mismatch, NaN/Inf handling divergence, or JSON float roundtrip corruption); failure of the Rust binary to build, pass tests, or execute cleanly without `unsafe` blocks or panics; or evidence that the two arms did not run independently (e.g., shared/copied output files or degenerate all-zero outputs). Note also that the artifact elides 26 of 29 head rows, 597 of 600 per-unit rows, 14 of 17 gate-check entries, and the explicit numeric parity threshold value (which lives in external diagnostics/code), and its non-gating repository health check failed `package_clippy` on `carnot-core` (lib) and timed out `repository_health`.

## WAS THAT CHECKED
Yes, for the scoped parity claim. Both independent engines executed over the same frozen upstream operands (`native_receipt` for the compiled `contrastive_energy_10121` binary and Python batch replay), producing distinct prediction files (different SHA-256 digests) with non-zero IEEE-754 machine-epsilon differences (`1.665e-16` to `5.684e-14`) across 11 of 13 parity statistics and across per-unit rows—confirming non-degenerate, independent float64 computation rather than shared output or constant zeros. Exact decision agreement was checked across all 600 items and 29 item heads (`decision_agreement_exact: true`), and maximum absolute numerical parity difference across all heads and CAL risk statistics was `5.684341886080802e-14`. Build, binary unit tests (`cargo_test` with `serde_json/float_roundtrip`), AST importer check, cold replay, and safe-Rust constraints (`unsafe_blocks: 0`, `panic_operations: 0`, `checked_bounds: true`, `finite_guards: true`) were checked and passed, and `verifier_is_oracle` is `false` with zero test-label access or model loading (appropriately, since no efficacy or generalization claim is made). The artifact lacks inline display of the elided rows/gates and the explicit parity tolerance threshold, and the non-gating `health_run` (`affects_gate: false`) failed `package_clippy` on `carnot-core` (lib) and timed out the full repository pytest suite, neither of which contradicts the scoped `ragtruth_qa_rust_parity` claim.

## EVIDENCE
- `honest_verdict`: `"complete_positive_v852_ragtruth_qa_rust_parity"`, `verdict_class`: `"positive"`, `ragtruth_qa_rust_parity_ready_score`: `1`
- `methodology`: `"All 600 QA items, 29 item heads, and five token heads. Independent native float64 scoring and CAL risk statistics. No fitting, annotation access, model load, efficacy claim, hardware speedup claim, or formal Kani proof."`
- `inference_substrate`: `"independent_python_and_safe_rust_float64_cpu_replay"`, `inference_substrate_class`: `"no_model_load"`, `verifier_is_oracle`: `false`
- `decision_agreement_exact`: `true`, `item_count`: `600`, `head_count`: `29`, `token_head_count`: `5`, `max_abs_parity_diff_overall`: `5.684341886080802e-14`
- `parity_summary` non-zero ULP-scale diffs: `tok_head_diff`: `5.684341886080802e-14`, `rank_gap_diff`: `4.263256414560601e-14`, `ecrc_slice_diff`: `3.552713678800501e-14`, `prob_all_heads_diff`: `2.1316282072803006e-14`, `sc_conformal_diff`: `2.1316282072803006e-14`, `fst_cp_diff`: `6.8833827526759706e-15`, `caelum_diff`: `4.773959005888173e-15`, `cfc_pac_diff`: `1.7763568394002505e-15`, `bbcrc_bcea_diff`: `2.220446049250313e-16`, `sev_ctrc_diff`: `2.220446049250313e-16`, `span_fdr_diff`: `1.6653345369377348e-16`, `compcrc_diff`: `0.0`, `scope_diff`: `0.0`
- `prediction_references`: `python` `sha256` `"sha256:9ac3a799ddfa9407e3650ef729a58793bc38db2e806bfa9391ca020672435f66"` vs `rust` `sha256` `"sha256:dbe5706fa4e72eea337e290d8c3f192f09262d59b2e24249fae4e24512bf3de7"`
- `native_receipt`: `name` `"native_score"`, `exit_code` `0`, `passed` `true`, `wall_time_s` `1.266760224942118`; `python_batch_s`: `1.5010896110907197`; `timing_is_gate`: `false`
- `gate_check_summary`: `ast_importers` `passed` `true`, `cargo_build` `exit_code` `0` `passed` `true`, `cargo_test` `exit_code` `0` `passed` `true`
- `kani_discipline_summary`: `checked_bounds` `true`, `finite_guards` `true`, `formal_kani_proof` `false`, `panic_operations` `0`, `unsafe_blocks` `0`
- `evaluator_vault_opened`: `false`, `test_label_access_count`: `0`, `owned_statement_coverage` `percent_covered`: `100.0`
- `health_run`: `affects_gate` `false`, `failed` `"package_clippy"` and `"repository_health"`, `gate_policy`: `"current_milestone_only_v1"`

## RECOMMENDATION
KEEP

## experiment_10122_v852_mmlu_logits_a.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
Because this is a data-collection scaffolding and receipt artifact rather than a comparative evaluation (it contains no baseline arms, accuracy/AUC metrics, labels, training, or generation), there is no scientific or comparative claim to refute. The only operational readiness claim implied by its positive shard-completion token is that shard A (300 MMLU items, 600 teacher-forced collection forwards plus 2 canary spot-check forwards) completed with exact archive/checkpoint reproducibility and without touching evaluation labels; that operational claim would be refuted by failed or missing forwards, incomplete item rows, non-zero canary logit drift, non-zero checkpoint replay diff, or non-zero label/vault access. Note that if downstream aggregation treats `verdict_class` = `positive` or `honest_verdict` = `complete_positive_v852_mmlu_logits_a` as a scientific efficacy win without filtering out scaffolding/receipt artifacts, that aggregation would misread the artifact, since the artifact lacks any comparative arms or evaluation labels.

## WAS THAT CHECKED
Yes, for operational receipt integrity: the artifact checks forward completion (`forward_calls_completed` vs `planned_forwards`), canary logit exactness (`spot_check_max_abs_logit_error`), checkpoint replay exactness (`checkpoint_resume_max_abs_diff`), label/vault isolation (`label_access_count`, `evaluator_vault_unopened`), and owned unit tests/coverage (`gate_check_summary`, `owned_statement_coverage`). No comparative or scientific efficacy checks were run, and none are claimed; the artifact lacks evaluation labels, comparator baselines, model generation, and training by design. An unrelated repository-wide `health_run` (`tests/python`) failed with CUDA OOM on a different model (`Gemma4-E4B-it`), explicitly marked `affects_gate: false`.

## EVIDENCE
- `methodology`: `"Authenticated public prompts; C2 memory clear and 1024 padded inputs in 512 token batches. Two teacher-forced passes per answer. Exact fresh forwards, float32 archives and atomic checkpoint replay. No evaluation labels, generation, training or scientific efficacy claim."`
- `honest_verdict`: `"complete_positive_v852_mmlu_logits_a"`, `verdict_class`: `"positive"`, `mmlu_logits_a_ready_score`: `1.0`
- `evaluator_vault_unopened`: `true`, `label_access_count`: `0`, `generated_tokens`: `0`, `inference_substrate_class`: `"model_load_no_generation"`, `small_ebm_training` `performed`: `false`, `verifier_is_oracle`: `false`
- `shard_spec`: `item_count`: `300`, `collection_forwards`: `600`, `spot_check_forwards`: `2`, `planned_forwards`: `602`; `total_live_forwards`: `602`; `forward_calls_completed`: `602`, `forward_calls_failed`: `0`
- `spot_check_max_abs_logit_error` `measured`: `0.0`; `checkpoint_resume_max_abs_diff`: `0.0`
- `owned_statement_coverage` `percent_covered`: `100.0`; `health_run` `affects_gate`: `false`

## RECOMMENDATION
KEEP

## experiment_10123_v852_mmlu_logits_b.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
There is no comparative, generalization, or scientific efficacy claim to refute: this is a data-collection and receipt artifact for a shard of MMLU prompts (indices 300–600) that explicitly disclaims any scientific efficacy claim and records itself as disqualified due to a failed verifier gate. To make a falsifiable comparative or efficacy claim, the artifact would need evaluation labels, comparator baselines, and a downstream scoring metric—none of which are present here. On the operational receipt itself, a contradiction would require claiming readiness/passing status despite `gate_failed:verifier_check`, non-zero checkpoint replay or spot-check error, mismatched forward counts, or label/vault access.

## WAS THAT CHECKED
No comparative or efficacy hypothesis was tested (no labels, no generation, no training, no rival arms). Operational and provenance checks were run and recorded: label/vault isolation (`label_access_count`, `evaluator_vault_opened`), forward execution counts (`current_work_receipt.invocation_counts`, `measured_forwards`, `shard_spec`), determinism/replay (`checkpoint_resume_max_abs_diff`, `spot_check_max_abs_logit_error`), and milestone gates (`gate_check_summary`, though the specific `verifier_check` failure record is within the 8 elided entries and the artifact self-reports as disqualified).

## EVIDENCE
- `"methodology": "Authenticated public prompts; C2 memory clear and 1024 padded inputs in 512 token batches. Two teacher-forced passes per answer. Exact fresh forwards, float32 archives and atomic checkpoint replay. No evaluation labels, generation, training or scientific efficacy claim."`
- `"honest_verdict": "complete_disqualified_v852_mmlu_logits_b"`
- `"verdict_class": "disqualified"`
- `"blocker": "gate_failed:verifier_check"`
- `"mmlu_logits_b_ready_score": 0.0`
- `"label_access_count": 0`
- `"evaluator_vault_opened": false`
- `"evaluator_vault_unopened": true`
- `"generated_tokens": 0`
- `"inference_substrate_class": "model_load_no_generation"`
- `"small_ebm_training"` with `"performed": false`
- `"measured_forwards": 602`
- `"checkpoint_resume_max_abs_diff": 0.0`
- `"spot_check_max_abs_logit_error": 0.0`
- `"verifier_is_oracle": false`

## RECOMMENDATION
KEEP

## experiment_10124_v852_mmlu_logits_c.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a data-collection and shard-readiness receipt for MMLU slice 600..900 (shard C) that explicitly makes no scientific efficacy, training, generation, or comparative claim, so there is no comparative hypothesis to refute and no baseline arm or label-based evaluation is present. For the artifact's operational readiness receipt itself, refutation would be any incomplete or failed forward pass (`measured_forwards` falling short of `planned_forwards` or non-zero `forward_calls_failed`), non-zero numerical drift on the fresh C2 canary logit spot-check (`spot_check_max_abs_logit_error`) or checkpoint replay (`checkpoint_resume_max_abs_diff`), any label or vault leakage (`evaluator_vault_opened` true or `label_access_count` > 0), incomplete rows (`status` other than `"completed"`), or failed owned milestone gates.

## WAS THAT CHECKED
Yes for the operational receipt checks: `current_work_receipt.invocation_counts` shows 602 of 602 forward calls completed with 0 failures (600 collection forwards for 300 items plus 2 spot-check forwards), `spot_check_max_abs_logit_error.measured` is 0.0, `checkpoint_resume_max_abs_diff` is 0.0, `evaluator_vault_unopened` is true with `label_access_count` 0, sampled `per_unit_rows`/`rows` have `status` `"completed"` (297 of 300 rows elided in the summary), and `owned_pytest` plus 100.0% owned statement coverage passed (`health_run` timed out on full-repo `pytest tests/python -q` at 300.08s, marked `affects_gate: false` under `current_milestone_only_v1`). No comparative arms, baselines, ground-truth accuracy metrics, or held-out evaluations were run because none are claimed; downstream consumers should treat `honest_verdict` / `verdict_class` only as shard-readiness completion (`mmlu_logits_c_ready_score` = 1.0), not as a scientific positive.

## EVIDENCE
- `"methodology": "Authenticated public prompts; C2 memory clear and 1024 padded inputs in 512 token batches. Two teacher-forced passes per answer. Exact fresh forwards, float32 archives and atomic checkpoint replay. No evaluation labels, generation, training or scientific efficacy claim."`
- `"honest_verdict": "complete_positive_v852_mmlu_logits_c"`, `"verdict_class": "positive"`, `"mmlu_logits_c_ready_score": 1.0`
- `"label_access_count": 0`, `"evaluator_vault_opened": false`, `"evaluator_vault_unopened": true`, `"generated_tokens": 0`, `"small_ebm_training"`, `"performed": false`, `"verifier_is_oracle": false`
- `"item_count": 300`, `"slice_start": 600`, `"slice_end": 900`, `"collection_forwards": 600`, `"spot_check_forwards": 2`, `"planned_forwards": 602`, `"measured_forwards": 602`, `"forward_calls_completed": 602`, `"forward_calls_failed": 0`
- `"checkpoint_resume_max_abs_diff": 0.0`, `"spot_check_max_abs_logit_error"`, `"comparison": "Fresh C2 canary logits versus retained float32 logits."`, `"measured": 0.0`
- `"status": "completed"`, `"name": "owned_pytest"`, `"passed": true`, `"percent_covered": 100.0`, `"affects_gate": false`, `"timed_out": true`

## RECOMMENDATION
KEEP

## experiment_10125_mmlu_admission.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
No comparative or scientific claim is made; this is a pre-execution gate-failure receipt. Its operational assertion that Exp10125 was blocked by a failed upstream gate would be refuted only if all four entries in `gates_evaluated` had `passed: true`, if `failed_upstream` / `failed_observed` disagreed with `gates_evaluated`, or if it reported a positive verdict despite being blocked.

## WAS THAT CHECKED
Yes, in `gates_evaluated` and the top-level diagnostic fields: 3 of 4 upstream gates passed and 1 failed (`exp10123-mmlu-logits-b` with `mmlu_logits_b_ready_score` equal to `0.0` instead of `1`), matching `gate_check_summary`, `status`, and `honest_verdict`. No experimental measurements or comparative arms exist because the run halted at `conductor_pre_gate` before executing.

## EVIDENCE
- `"schema": "blocked_gate_check_v1"`
- `"status": "blocked"`
- `"duration_s": 0.0`
- `"honest_verdict": "blocked_gate_check_failed"`
- `"blocked_at_layer": "conductor_pre_gate"`
- `"gate_check_summary": "gate-unsat(final): 1 of 4 gate(s) failed; first failure: exp10123-mmlu-logits-b.mmlu_logits_b_ready_score (actual=0.0 == expected=1)"`
- `"upstream": "exp10123-mmlu-logits-b"`
- `"artifact_field": "mmlu_logits_b_ready_score"`
- `"actual": 0.0`
- `"expected": 1`
- `"passed": false`

## RECOMMENDATION
KEEP

## experiment_10130_v852_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is an administrative reconciliation and gating receipt with no model load, no evaluation rows, and no comparative or scientific claim; it explicitly reports a blocked upstream status rather than a positive outcome. The only observation that would contradict its administrative status is if the cited upstream blockers (experiment 10123 disqualified on verifier_check, experiment 10125 blocked at conductor_pre_gate, and experiments 10126-10129 missing) were actually passing, or if any of the 7 elided checks in gate_check_summary.checks failed despite g1-g4 being reported true. The artifact lacks any scientific measurement rows, and the provided JSON is truncated after mmlu_science_summary.measured_summary_reference.sha256.

## WAS THAT CHECKED
No scientific or comparative claim was tested because no model was loaded and upstream dependencies were blocked/missing. For administrative reconciliation, yes in part: gate_check_summary.upstream_blockers, identity_issues, and mmlu_science_summary.dependency_outcomes record the specific upstream failures and missing producers, and three owned code checks (owned_tests, ast_importer_check, ruff) are shown passing while non-gating health_run timeouts (historical_e2e, repository_health) are transparently logged. Seven additional entries in gate_check_summary.checks are elided and the remainder of the artifact beyond mmlu_science_summary.measured_summary_reference.sha256 is truncated.

## EVIDENCE
`"honest_verdict": "blocked_v852_upstream_reconciliation"`
`"claim_scope": "Administrative reconciliation only. No scientific success is inferred."`
`"MODEL_SPECS": []`
`"generated_tokens": 0`
`"inference_substrate": "no_model_load_v852_capstone"`
`"inference_substrate_class": "no_model_load"`
`"current_measurement": false`
`"measured_outcome_available": false`
`"disposition": "missing"`
`"scientific_success_inferred": false`
`"upstream_affects_owned_readiness": false`
`"affects_gate": false`
`"honest_verdict": "complete_disqualified_v852_mmlu_logits_b"`
`"honest_verdict": "blocked_gate_check_failed"`
`"honest_verdict": "blocked_missing_producer"`

## RECOMMENDATION
KEEP
