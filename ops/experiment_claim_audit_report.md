# Experiment claim-refutation audit

One question per artifact: what would REFUTE the headline claim, and was that
checked? Fabrication is out of scope (adversarial_verify covers it); this audit
targets claims that are true by construction, circular, in-sample, baseline-weak,
or contradicted by their own rows.

This audit never edits an artifact and never blocks anything. It surfaces; the
operator decides. Verdicts downgraded to CANNOT_DETERMINE by the audit-integrity
guard rest on evidence the reviewer could not have read -- do NOT act on them.

**PARTIAL RUN** -- wall-clock budget 750s exhausted after 7 of 8 artifact(s).

| verdict | count |
|---|---|
| CLAIM_SUPPORTED | 3 |
| NO_CLAIM | 1 |
| CANNOT_DETERMINE | 3 |

## experiment_10011_v844_wiki_admission.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a dataset-admission and synthesis receipt artifact, not an empirical comparative experiment; it lacks model inference, comparator arms, ground-truth labels, configuration perturbations, and conformal coverage or efficacy evaluations, and explicitly disclaims measuring scientific efficacy. For its purely operational admission status (that the 900-item Wikipedia diagnostic dataset was deterministically synthesized and admitted without opening labels), refutation would be a non-zero `max_abs_recompute_diff`, non-zero `nan_count` or `inf_count`, a `label_access_count` above zero or `evaluator_vault_unopened` being false, `split_counts` failing to sum to `admitted_item_count`, or a failure in any gating check under `gate_check_summary`.

## WAS THAT CHECKED
Yes, for the operational admission receipt (no comparative or scientific efficacy claim is made, and the artifact lacks label-based accuracy metrics, rival baselines, and multi-configuration perturbations). Deterministic recomputation (`max_abs_recompute_diff`, `cold_replay`, and per-unit entries in `per_unit_rows`/`rows`), finiteness (`nan_count`, `inf_count`), label-vault isolation (`label_access_count`, `evaluator_vault_unopened`), split totals (`split_counts` summing 240 + 300 + 360 = 900), and milestone gates (`gate_check_summary`, `owned_statement_coverage`) were checked and passed. The full-suite `repository_health` check in `health_run` timed out, but it is explicitly non-gating (`affects_gate` is false under `current_milestone_only_v1`).

## EVIDENCE
- `"task_classification": "synthesis_only"`
- `"inference_substrate_class": "no_model_load"`
- `"scientific_efficacy_measured": false`
- `"configuration_perturbation_measured": false`
- `"conformal_coverage_measured": false`
- `"runtime_configuration_count": 1`
- `"label_access_count": 0`
- `"evaluator_vault_unopened": true`
- `"MODEL_SPECS": []`
- `"generated_tokens": 0`
- `"inference_invoked": false`
- `"weights_loaded_for_inference": false`
- `Label-free frozen-logit diagnostics only.`
- `"honest_verdict": "complete_positive_v844_wiki_admission"`
- `"verdict_class": "positive"`
- `"wiki_admission_ready_score": 1`
- `"admitted_item_count": 900`
- `"max_abs_recompute_diff": 0.0`
- `"nan_count": 0`
- `"inf_count": 0`
- `"gate_policy": "current_milestone_only_v1"`
- `"affects_gate": false`
- `"repository_health"`

## RECOMMENDATION
KEEP

## experiment_10012_v844_wiki_prospective_energy.json

**CANNOT_DETERMINE**

> Audit-integrity guard: quoted evidence [' with '] does not appear in the artifact, so this verdict was downgraded and must not be acted on.

## VERDICT
CLAIM_REFUTED_BY_OWN_DATA

## THE HEADLINE CLAIM
The Wikipedia prospective energy experiment (`experiment_10012_v844_wiki_prospective_energy`) achieved a complete positive static result (`complete_positive_v844_wiki_prospective_static`) with `localized_contrastive_energy` as the primary arm under primary-first FST-CP calibration (`alpha=.10`, `delta=.05`, `n_min=29`).

## WHAT WOULD REFUTE IT
Any of the following observations falsifies a `complete_positive` verdict for this experiment:
1. The designated `primary_arm` (`localized_contrastive_energy`) failing to certify any accepted items at the primary Lane B1 FST-CP target (`alpha = 0.1`, `delta = 0.05`, `n_min = 29`) on `CAL240`.
2. A cheaper non-energy baseline (`probability_length_rich`) or unchanged out-of-domain transfer heads tying or beating `localized_contrastive_energy` in certified acceptance across alpha levels.
3. No prospective held-out evaluation having occurred (only `TRAIN360` and `CAL240` labels accessed, leaving the remaining 300 of 900 items unscored against ground truth), no target certificate being claimed, and the only universal passing check (`multialpha_monotonicity_summary`) being true by construction for nested threshold sets of a fixed score.

## WAS THAT CHECKED
Yes for calibration performance and rival comparisons—and refutation occurred directly in the artifact's own tables (`pure_cal240_calibration_summary` and `multialpha_monotonicity_summary`):
- On `CAL240`, `localized_contrastive_energy` failed certification at the primary `alpha = 0.1` target (`certified: false`, `accepted_count: 0`, `upper_risk: 0.1188541227005608` at the first tested threshold).
- Across all 900 evaluated items at `alphas` `[0.1, 0.2, 0.4]`, the non-energy baseline `probability_length_rich` strictly beat `localized_contrastive_energy` at every alpha (`350` vs `0`, `438` vs `375`, `690` vs `664`). On `CAL240`, `combined_rich` also beat `localized_contrastive_energy` at every alpha (`101` vs `0`, `129` vs `107`, `177` vs `173`), and five unchanged transfer heads (`readme_localized_transfer`, `nlifever_localized_transfer`, `tool_localized_transfer`, `acl_touckan_transfer`, `qa_localized_transfer`) achieved non-zero acceptance at `alpha = 0.1` where `localized_contrastive_energy` accepted `0`.
- No for prospective held-out generalization: the artifact lacks ground-truth evaluation on the 300 prospective items outside `TRAIN360` and `CAL240`, explicitly declines to claim target certificates or sampling assumptions, and relies on a `multialpha_monotonicity_summary` nesting check that passes vacuously even for arms with `0` acceptances at all alphas (`length_only`, `cgm_prob_control`, `cgm_semantic_energy`). Note that the provided JSON is truncated mid-way through `pure_cal240_calibration_summary`, so downstream sections (e.g., Lane A, Lane B2, Lane B3, and `probability_length_rich`'s per-threshold `CAL240` table) are not visible, but the complete `localized_contrastive_energy` calibration block and full 23-arm monotonicity table already contradict the `complete_positive` verdict.

## EVIDENCE
- `"honest_verdict": "complete_positive_v844_wiki_prospective_static"`
- `"primary_arm": "localized_contrastive_energy"`
- `"methodology"` contains `"Lane B1 primary-first FST-CP alpha=.10 delta=.05 n_min=29"`
- Under `"pure_cal240_calibration_summary"` -> `"arms"` -> `"localized_contrastive_energy"`: `"target_certificate_claimed": false`, `"sampling_assumptions_established": false`
- Under `"pure_cal240_calibration_summary"` -> `"arms"` -> `"localized_contrastive_energy"` -> `"targets"` -> `"0.1"`: `"accepted_count": 0`, `"alpha": 0.1`, `"certified": false`, `"n_min": 29`, `"threshold": null`, `"upper_risk": null`, and under `"tested"`: `"accepted_count": 38`, `"errors": 1`, `"passed": false`, `"upper_risk": 0.1188541227005608`
- Under `"pure_cal240_calibration_summary"` -> `"arms"` -> `"localized_contrastive_energy"` -> `"targets"`: `"0.2"` has `"accepted_count": 107`, `"certified": true`; `"0.4"` has `"accepted_count": 173`, `"certified": true`
- Under `"pure_cal240_calibration_summary"` -> `"arms"` -> `"combined_rich"` -> `"targets"`: `"0.1"` has `"accepted_count": 101`, `"certified": true`, `"upper_risk": 0.06102210260854335`; `"0.2"` has `"accepted_count": 129`, `"certified": true`; `"0.4"` has `"accepted_count": 177`, `"certified": true`
- Under `"pure_cal240_calibration_summary"` -> `"arms"` -> `"nlifever_localized_transfer"` -> `"targets"` -> `"0.1"`: `"accepted_count": 61`, `"certified": true`; and `"acl_touckan_transfer"` -> `"targets"` -> `"0.1"`: `"accepted_count": 33`, `"certified": true`
- Under `"multialpha_monotonicity_summary"` -> `"arms"` (`"alphas"` `0.1`, `0.2`, `0.4`; `"evaluated_item_count": 900`):
  - `"localized_contrastive_energy"` -> `"accepted_counts"`: `0`, `375`, `664`
  - `"probability_length_rich"` -> `"accepted_counts"`: `350`, `438`, `690`
  - `"combined_rich"` -> `"accepted_counts"`: `365`, `478`, `661`
  - `"readme_localized_transfer"` -> `"accepted_counts"`: `269`, `406`, `658`
  - `"nlifever_localized_transfer"` -> `"accepted_counts"`: `221`, `266`, `644`
  - `"tool_localized_transfer"` -> `"accepted_counts"`: `171`, `309`, `631`
  - `"acl_touckan_transfer"` -> `"accepted_counts"`: `134`, `379`, `660`
  - `"qa_localized_transfer"` -> `"accepted_counts"`: `123`, `239`, `522`
  - `"length_only"`, `"cgm_prob_control"`, `"cgm_semantic_energy"` -> `"accepted_counts"`: `0`, `0`, `0` with `"passed": true`, `"violation_count": 0`
  - `"adaptation": "Static FST acceptance nesting check; no online optimization, online coverage or regret guarantee claimed"`
- `"label_access_count": 600`, `"label_access_roles"`: `"TRAIN360"`, `"CAL240"`

## RECOMMENDATION
CORRECT_THE_RECORD

## experiment_10013_v844_wiki_shifted_self_learning.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
This experiment reports an honest null (`complete_null_v844_wiki_online_predictions`) with sealed, crash-recoverable causal `STREAM360` online predictions, zero `CAL240`/`TEST300` label access, non-interfering diagnostic shadows, and only a descriptive `STREAM360` prequential Brier comparison between ACL and FEVER warm starts with no `TEST300` efficacy claim.

## WHAT WOULD REFUTE IT
Any of the following observations in the artifact's own data would refute the claim:
1. Label leakage across splits or before block prediction (e.g., `CAL240` or `TEST300` label access count > 0, or a block-0 adaptive arm differing from its frozen prior before any `TRAIN360` release).
2. A positive efficacy claim or hidden win contradicted by the null verdict, or internal inconsistency between `prequential_brier_by_arm`, `warm_start_comparison_summary`, and the underlying block/unit rows (e.g., `fever_brier < acl_brier` while naming `"acl"` as descriptive winner).
3. Non-deterministic crash recovery (`max_abs_diff > 0` or differing full vs. resumed state hashes) or diagnostic shadows mutating learner state (`learner_state_hash_before != learner_state_hash_after`) while claiming `non_interfering: true` and `wiki_online_predictions_ready_score: 1`.
4. Note on scope/lacks: because `rows` (81 of 84 entries elided) and `per_unit_rows` (2,517 of 2,520 entries elided) are truncated in the artifact view, full block-by-block recomputation of the arm means cannot be verified here, and `TEST300` generalization is intentionally unchecked in this artifact.

## WAS THAT CHECKED
Yes, across the five review dimensions:
- Could it have failed / real rival: Yes. Seven arms were evaluated causally across 12 blocks (`block_size: 30`, `label_delay_blocks: 1`), including strong non-energy adaptive rivals (`adaptive_probability_length_rich_from_acl` and `adaptive_probability_length_rich_from_fever`). Those simpler rivals beat both localized-energy arms and `adaptive_kan_cl_refit`, directly supporting the `"null"` verdict rather than overclaiming a win. The `warm_start_comparison_summary` could have gone either way (FEVER beats ACL on block 2) and explicitly notes the source-domain/context-length confound in `config_shift_shadow_summary.methodology` while disclaiming any `TEST300` efficacy claim.
- Oracle / verifier circularity: Checked; `verifier_is_oracle` is `false`, labels are released `TRAIN360` scalars, and all conformal/shift shadow diagnostics explicitly set `formal_guarantee_claimed: false` and `non_interfering: true`.
- What the model saw: Checked via `label_access_audit` (`CAL240: 0`, `TEST300: 0`, `TRAIN360: 360`), `test300_label_access_count: 0`, and block-0 equality between `frozen_fever_prior` and `adaptive_localized_energy_from_fever` (`0.42333214497760085`) and between `frozen_acl_prior` and block-0 `acl_brier` (`0.15275090676460876`). Upstream cached-feature provenance (`no_model_load`, `inference_invoked: false`) is disclosed transparently.
- Operational integrity & rows: Checked via `exit73_recovery_summary` (exit code 73 crash, `max_abs_diff: 0.0`, identical full/resumed state hashes) and matching `learner_state_hash_before`/`learner_state_hash_after` across all shadows. No invalid-row flags are hidden; the full-repo `health_run` timeout is explicitly reported with `affects_gate: false`. The elided entries of `rows` and `per_unit_rows` are not inspectable in full in this view.

## EVIDENCE
- `"honest_verdict": "complete_null_v844_wiki_online_predictions"`
- `"verdict_class": "null"`
- `"wiki_online_predictions_ready_score": 1`
- `"verifier_is_oracle": false`
- `"inference_substrate_class": "no_model_load"`
- `"inference_invoked": false`
- `"adaptive_probability_length_rich_from_acl": 0.12070817222243836`
- `"adaptive_probability_length_rich_from_fever": 0.1211642076512749`
- `"adaptive_localized_energy_from_acl": 0.13941715683805864`
- `"adaptive_localized_energy_from_fever": 0.1521273724099253`
- `"adaptive_kan_cl_refit": 0.1574557636834159`
- `"frozen_acl_prior": 0.2744511992874474`
- `"frozen_fever_prior": 0.3794485386896573`
- `"descriptive_winner": "acl"`
- `"fever_minus_acl_brier": 0.012710215571866662`
- `"scope": "STREAM360 prequential evidence only; no TEST300 efficacy claim."`
- `"CAL240": 0`
- `"TEST300": 0`
- `"TRAIN360": 360`
- `"test300_label_access_count": 0`
- `"brier": 0.42333214497760085`
- `"brier": 0.15275090676460876`
- `"e2e_020_exit_code_observed": 73`
- `"e2e_020_recovery_max_abs_diff": 0.0`
- `"complete_state_hash": "sha256:a24941fd44b6c8498cb059d804a21b22071e1f544aa1e7c3a1199b0e7a3a342f"`
- `"resumed_state_hash": "sha256:a24941fd44b6c8498cb059d804a21b22071e1f544aa1e7c3a1199b0e7a3a342f"`
- `"non_interfering": true`
- `"formal_guarantee_claimed": false`
- `"learner_state_hash_before": "sha256:a24941fd44b6c8498cb059d804a21b22071e1f544aa1e7c3a1199b0e7a3a342f"`
- `"learner_state_hash_after": "sha256:a24941fd44b6c8498cb059d804a21b22071e1f544aa1e7c3a1199b0e7a3a342f"`

## RECOMMENDATION
KEEP

## experiment_10014_v844_wiki_decision_audit.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
On the held-out official Wikipedia TEST300 audit (`complete_null_v844_wiki_decision_audit`, `independent_generalization_score = 0`), the frozen and adaptive energy arms fail to outperform the strong probability-plus-length baseline (`probability_length_rich` and its adaptive counterparts).

## WHAT WOULD REFUTE IT
This null claim would be refuted by either: (1) a positive paired-bootstrap contrast (95% CI strictly above 0 on AUROC or Brier) showing a primary energy arm (`localized_contrastive_energy`, its adaptive variants, or another primary energy model in the elided contrasts) beating the serious baseline (`probability_length_rich` / `adaptive_probability_length_rich_*`) on the 300-item held-out test split or within length-controlled strata; or (2) a degenerate evaluation in which a positive result could not have occurred (e.g., constant predictions, zero headroom, or label leakage favoring the control). Note that the artifact excerpt elides 26 entries of `paired_bootstrap_contrasts`, 12 entries of `online_bootstrap_contrasts`, 6 entries of `nonlinear_energy_certification_summary.contrasts`, and truncates `per_unit_rows` after the third item, so those elided contrasts cannot be independently inspected from this excerpt alone.

## WAS THAT CHECKED
Yes. Refutation was genuinely possible and was checked across the primary, stratified, and online contrasts:
1. Could a positive result have happened? Yes. The test set has 300 balanced official test items (150 errors), `probability_length_rich` sits around 0.947–0.953 AUROC and 0.077–0.093 Brier across tertiles (leaving real headroom), and `localized_contrastive_energy` produces non-degenerate scores (0.910–0.958 AUROC, with small positive point estimates on the short tertile and exact length-matched pairs). Although the frozen conformal decision rule abstained on all 300 items for both frozen arms (`accepted_count = 0` in all tertiles), the primary AUROC/Brier contrasts, probability-cut accepted error, and online adaptive acceptance rates (72–102 accepted items) all operated normally and favored the baseline.
2. Oracle and leakage check: `verifier_is_oracle` is false (ground truth comes from opened `lettucedetect-wikipedia` test labels), `authentication_monotonic_timestamp_ns` precedes `label_open_monotonic_timestamp_ns`, and `no_test_threshold_selection` is true.
3. Serious rival check: The primary control is `probability_length_rich` (and `adaptive_probability_length_rich_*` online), which matches or beats every visible energy arm. The two visible `"win"` contrasts are against weak comparators only: `cgm_semantic_energy` beats `cgm_prob_control` (`+0.1415` AUROC), yet both lose heavily to `probability_length_rich` (`-0.2290` and `-0.3705` AUROC); similarly, `adaptive_localized_energy_from_fever` beats the chance-level `frozen_fever_prior` (`0.5073` AUROC) while trailing `adaptive_probability_length_rich_from_fever` (`0.9340` vs `0.9542` AUROC). The headline appropriately refuses to claim a win from those weak-baseline contrasts.
4. Consistency and elision check: All visible primary, tertile, length-matched, online-vs-strong-baseline, and nonlinear-energy (`touckan_energy` vs `kan_tsl_energy`) contrasts are `"null"` or `"loss"`, all 7 `online_arm_metrics` show both `adaptive_probability_length_rich_*` arms ahead of every adaptive energy arm, and both `row_lint` and `verifier_check` passed on the full candidate artifact. (The `repository_health` full-repo pytest timeout is non-gating and unrelated to the experimental claim.)

## EVIDENCE
- Headline verdict and audit protocol: `honest_verdict` = `"complete_null_v844_wiki_decision_audit"`, `independent_generalization_score` = `0`, `official_test_in_test300_count` = `300`, `authentication_monotonic_timestamp_ns` = `2115770276209447` < `label_open_monotonic_timestamp_ns` = `2115770296136212`, `no_test_threshold_selection` = `true`.
- Primary frozen contrast in `paired_bootstrap_contrasts`: `"localized_contrastive_energy"` vs `"probability_length_rich"` yields `auroc` `point` = `-0.02124444444444451` (`lower` = `-0.04763387471531555`, `upper` = `0.002860630901934607`, `result` = `"null"`) and `brier` `point` = `-0.015256255118270001` (`lower` = `-0.03633986631503472`, `upper` = `0.00528122182618796`, `result` = `"null"`).
- Weak-comparator secondary win does not overturn the primary loss: in `cgm_secondary_contrast`, `"cgm_semantic_energy"` vs `"cgm_prob_control"` has `point` = `0.14151111111111114` (`result` = `"win"`), whereas in `paired_bootstrap_contrasts`, `"cgm_semantic_energy"` vs `"probability_length_rich"` has `point` = `-0.22897777777777784` (`result` = `"loss"`).
- Length-controlled diagnostics in `length_tertile_invariance_summary`: `"localized_contrastive_energy"` vs `"probability_length_rich"` is `"null"` in `long` (`point` = `-0.04201680672268904`), `medium` (`point` = `-0.026792750197005555`), `short` (`point` = `0.0043724279835390956`), and `length_matched_pairs` (`pair_count` = `89`, `auroc` `point` = `0.011235955056179775`, `brier` `point` = `-0.013620195269129009`, both `"null"`).
- Online contrasts in `online_bootstrap_contrasts` and `online_arm_metrics`: `"adaptive_localized_energy_from_fever"` vs `"adaptive_probability_length_rich_from_fever"` has `point` = `-0.020266666666666655` (`result` = `"null"`), `"adaptive_localized_energy_from_acl"` vs `"adaptive_probability_length_rich_from_acl"` has `point` = `-0.021644444444444355` (`result` = `"null"`), and the sole visible online `"win"` (`point` = `0.42662222222222224`) is against `"frozen_fever_prior"` (`auroc` = `0.5073333333333333`), while `"adaptive_probability_length_rich_from_fever"` (`auroc` = `0.9542222222222222`) exceeds `"adaptive_localized_energy_from_fever"` (`0.9339555555555555`) and `adaptive_kan_cl_refit` (`0.9368888888888889`).
- Nonlinear energy diagnostic in `nonlinear_energy_certification_summary`: `"touckan_energy"` vs `"kan_tsl_energy"` returns `result` = `"null"` across visible alphas (`diagnostic_only` = `true`).
- Consistency checks in `final_artifact_checks`: `"verifier_check"` (`passed` = `true`, `flag_count` = `0`) and `"row_lint"` (`passed` = `true`).

## RECOMMENDATION
KEEP

## experiment_10015_v844_wiki_complete_cost.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
Experiment 10015 achieves a `complete_positive_v844_wiki_complete_cost` verdict (`cost_inventory_ready_score = 1`, `adaptation_cost_ready_score = 1`) for a complete-cost inventory, adaptation-guard overhead measurement, and paired preparation/inference reuse benchmark on the first 100 sealed Wikipedia TEST300 requests across three fresh GPU1 processes.

## WHAT WOULD REFUTE IT
Any of the following observations would refute or show overstatement of the `complete_positive` verdict: (1) the gating criteria that award `complete_positive_v844_wiki_complete_cost`, `cost_inventory_ready_score = 1`, and `adaptation_cost_ready_score = 1` test only software/coverage checks or are true by construction while all substantive cost/A/B outcomes carry `affects_gate = false`; (2) the truncated results for the paired preparation A/B (`uncached` vs `reused` with cache construction charged separately) or the three inference arms (`uncached/reused/uncached`) claim a speedup or positive gain when the reused arm ties or loses (notably, in `current_work_receipts`, process `"1"` took 289.76s vs 287.88s for `"0"` and 289.70s for `"2"`); (3) any of the elided `per_unit_rows` (297 of 300, including all rows from processes 1 and 2) exhibit non-equal prep tensors, drift, missing keys, or inconsistent component clocks; or (4) any of the 8 elided checks in `gate_check_summary` failed or omitted a required validity check, or the timed-out `repository_health` run masks a regression in shared code.

## WAS THAT CHECKED
No — the provided artifact excerpt is incomplete and prevents checking the verdict's criteria and primary comparative outputs. Specifically:
- The JSON is hard-truncated mid-object inside `phase_timings_s` at `gpu0_00071_cache_construction`, cutting off every top-level key alphabetically after `phase_timings_s` (including any paired preparation A/B summary, `uncached/reused/uncached` inference-arm summary, readiness/verdict criteria, summary rationale, and `verifier_is_oracle`, which the mechanical pre-pass confirms exists in the full file).
- `methodology` is truncated mid-text (`"Released ...(550 chars)"`).
- `gate_check_summary` elides 8 of 11 entries, showing only `ast_importers`, `owned_pytest`, and `coverage_combine` while all four visible empirical/health blocks (`amdahl_ceiling_summary`, `complete_service_latency_summary`, `persistent_model_amortization_summary`, `health_run`) have `affects_gate = false` and `health_run` (`repository_health`) timed out (`passed = false`, `exit_code = -9`).
- `per_unit_rows` elides 297 of 300 entries, showing only 3 rows from `process = 0` and none from `process = 1` or `process = 2`.
- On the narrow subset that IS visible, falsifiable reproducibility, parity, and non-leakage checks were executed and passed (`all_prep_tensors_equal = true`, `cross_process_max_abs_drift = 0.0`, `max_cross_process_prob_diff = 0.0`, `native_decision_parity_rate = 1.0`, `evaluator_vault_opened = false`, `test300_label_access_count = 0`, `noninterference = true`, `readback_exact = true`), and visible summaries disclaim speedup and efficacy claims (`local_speedup_claim = false`, `no held-out efficacy or paper reproduction claim`). Without the truncated keys and elided gates/rows, however, it cannot be determined whether `complete_positive_v844_wiki_complete_cost` was genuinely exposed to refutation or whether the omitted sections overstate or contradict it.

## EVIDENCE
- `"honest_verdict": "complete_positive_v844_wiki_complete_cost"`
- `"cost_inventory_ready_score": 1`, `"adaptation_cost_ready_score": 1`
- `"methodology": "First100 sealed Wikipedia TEST300 public requests; three fresh exclusive GPU1 pad1024 FP32 flash-attention processes. Two memory-cleared teacher-forced passes per item, zero generation or TEST annotations. Frozen Exp10012 static and Exp10013 online heads and CAL240 cuts. Paired preparation A/B in alternating order, inference arms uncached/reused/uncached, construction charged separately. Released ...(550 chars)"`
- `amdahl_ceiling_summary`, `complete_service_latency_summary`, `persistent_model_amortization_summary`, `health_run`: `"affects_gate": false`
- `amdahl_ceiling_summary`, `external_hardware_rust_map`: `"local_speedup_claim": false`
- `adaptation_guard_overhead`: `"scope": "Released TRAIN360 durable KAN-CL and causal diagnostic guards; no held-out efficacy or paper reproduction claim"`, `"noninterference": true`, `"readback_exact": true`, `"test300_label_access_count": 0`
- `gate_check_summary`: `"name": "ast_importers"`, `"name": "owned_pytest"`, `"name": "coverage_combine"`, `"... 8 more entries elided ..."`
- `"gate_policy": "current_milestone_only_v1"`
- `health_run`: `"name": "repository_health"`, `"exit_code": -9`, `"passed": false`, `"timed_out": true`
- `current_work_receipts`: `"current_run_id": "0"` (`"duration_s": 287.875925482`), `"current_run_id": "1"` (`"duration_s": 289.764985682`), `"current_run_id": "2"` (`"duration_s": 289.697845592`)
- `per_unit_rows`: `"... 297 more entries elided ..."`
- `phase_timings_s`: `"gpu0_00071_cache_construction"`
- `"all_prep_tensors_equal": true`, `"cross_process_max_abs_drift": 0.0`, `"max_cross_process_prob_diff": 0.0`, `"native_decision_parity_rate": 1.0`, `"evaluator_vault_opened": false`

## RECOMMENDATION
NARROW_CLAIM

## experiment_10016_v844_wiki_rust_parity.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
An independent zero-unsafe pure-Rust float64 replay implementation achieves complete numerical and decision parity with the Python reference across 900 Wikipedia items, 23 frozen item heads, and 3 token heads, with an explicitly descriptive-only 3.30x batch compute speedup.

## WHAT WOULD REFUTE IT
Any decision mismatch (`decision_agreement_rate` below 1.0) on any of the 23 item heads, 3 splits (CAL240, TEST300, TRAIN360), or 3 token heads; float64 probability, token-score, or conformal p-value divergence exceeding machine-epsilon tolerance; a nonzero `unsafe_block_count`; a failed or missing independent Rust execution (or exact 0.0 differences everywhere indicating copied/echoed outputs rather than independent float64 execution); missing or dropped items below 900; or parity failure on the downstream conformal/span diagnostics named in `methodology` (FST-CP, SCRC, SAFER, SCoRE, CiteGuard Span-FDR BH/BY, HG-CRC, frozen CSA certificates, CLIFT, e-Closure, and byte-aligned spans) or degenerate constant-decision inputs masked by agreement rates.

## WAS THAT CHECKED
Yes, for the core numerical and decision parity claim: the artifact records an independent execution of the compiled Rust release binary (`rust_evaluation`, exit code 0, passed true, 999.54 ms batch vs. 3301.14 ms Python batch) over all 900 items (`CAL240` 240 + `TEST300` 300 + `TRAIN360` 360), all 23 item heads, and all 3 token heads, plus `owned_pytest`, `ruff`, and `format` gates passing and `unsafe_block_count` equal to 0. Crucially, the reported continuous diffs are small nonzero IEEE-754 float64 ULPs (5.55e-17 to 6.66e-16 on item probabilities, 6.66e-16 to 1.33e-15 on DS-CP p-values, and 1.11e-16 to 2.22e-16 on token heads), demonstrating genuine independent computation that could have diverged rather than a true-by-construction echo. There is no verifier-as-oracle circularity (`verifier_is_oracle` is false) and no held-out generalization or live-LLM claim (`inference_substrate_class` is `no_model_load`, `inference_invoked` is false, and batch speedup is explicitly scoped as descriptive only). What the top-level JSON lacks are separate per-procedure numeric diff fields for FST-CP, SCRC, SAFER, SCoRE, CiteGuard Span-FDR BH/BY, HG-CRC, CSA, CLIFT, e-Closure, and byte-aligned spans (beyond overall `decision_agreement_rate`, the external `per_unit_rows.json` reference, and elided `gate_check_summary` entries) as well as decision positive/negative class counts; additionally, non-gating repo-wide `health_run` checks (`repository_fmt`, `repository_clippy`, `repository_health`) failed or timed out, though these do not contradict the parity measurement.

## EVIDENCE
- `"honest_verdict": "complete_positive_v844_wiki_rust_parity"`, `"verdict_class": "positive"`, `"wiki_rust_parity_ready_score": 1`, `"verifier_is_oracle": false`
- `"name": "rust_evaluation"`, `"exit_code": 0`, `"passed": true`, `"unsafe_block_count": 0`
- `"item_count": 900`, `"row_count": 900`, `"head_count": 23`, `"token_head_count": 3`
- `"item_count": 240`, `"item_count": 300`, `"item_count": 360`
- `"decision_agreement_rate": 1.0`
- `"max_abs_prob_diff_all_heads": 6.661338147750939e-16`, `"max_abs_prob_diff": 5.551115123125783e-17`, `"max_abs_dscp_pvalue_diff": 1.3322676295501878e-15`
- `"token_max_abs_diff": 2.220446049250313e-16`, `"max_abs_diff": 1.1102230246251565e-16`, `"max_abs_smoothed_pvalue_diff": 0.0`
- `"python_batch_ms": 3301.1443447321653`, `"rust_batch_ms": 999.538053`, `"descriptive_batch_speedup_x": 3.3026700032321483`, `"timing_scope": "single CPU float64 batch; excludes IO and process startup; descriptive only"`
- `"inference_substrate_class": "no_model_load"`, `"inference_invoked": false`, `"affects_gate": false`

## RECOMMENDATION
KEEP

## experiment_10017_v844_thirteen_benchmark_regime_synthesis.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
An aggregation-only regime synthesis across 13 authenticated benchmark audits yields a complete null verdict (`complete_null_v844_thirteen_benchmark_regime_synthesis`).

## WHAT WOULD REFUTE IT
A positive primary gate outcome on one or more of the 13 benchmarks—such as `localized_contrastive_energy` passing the primary decision-audit gate or beating rival baselines like `probability_length_rich` on the primary regime-synthesis criterion—would refute a complete null claim, as would a mismatch between the verdict and the aggregated per-benchmark rows (e.g., silent exclusion of passing benchmarks, misread keys, or unreported positive certifications). Because the artifact text lacks the `honest_verdict` block, the primary gate definitions and decision-audit synthesis tables, any top-level keys after `conformal_certification_regime_summary`, and at least 5 of the 13 benchmarks (including the entire `open-domain` regime), it is also impossible to verify whether the non-null conformal certifications visible in the excerpt (e.g., `calibration_certified: true` on `readme`, `nlifever`, `summ`, `acl`, `tool`, and `fever`'s `safer_clopper_pearson_cal150` with `target_certificate_claimed: true`) are properly excluded from or contradict the headline null.

## WAS THAT CHECKED
No. The provided artifact JSON is truncated mid-object inside `conformal_certification_regime_summary` -> `grounded long-form synthesis` -> `acl` -> `probability_length_rich` -> `0.1` -> `sealed_calibration` -> `tested`. As a result, the excerpt lacks: (1) all top-level fields after `conformal_certification_regime_summary`, including the `honest_verdict` text, primary gate criteria, per-benchmark decision-audit metrics, regime synthesis tables, and row-validity accounting; (2) 10 of the 13 `authenticated_audit_references` entries (elided); and (3) at least 5 of the 13 benchmarks in `conformal_certification_regime_summary` (including `general` / the `open-domain` regime). Moreover, the visible `conformal_certification_regime_summary` protocols for `fever` and `summ` explicitly set `affects_gate: false`, confirming that the gate-determining evidence for the `complete_null` verdict is not in the visible portion of the artifact.

## EVIDENCE
- `"aggregation_only": true`
- `"benchmark_count": 13`
- `"authenticated_audit_references"` with `"... 10 more entries elided ..."` and `"regime": "open-domain"`
- `"conformal_certification_regime_summary"`
- `"affects_gate": false` (under `"fever"` and `"summ"` protocols)
- `"available": false` (under `"qa"` and `"dialogue"`)
- `"target_certificate_claimed": false` (on `"qa"`, `"fever"`, `"readme"`, `"tool"`, `"nlifever"`, `"dialogue"`, `"summ"`)
- `"target_certificate_claimed": true` (under `"fever"` -> `"protocol"` -> `"comparison_methods"` -> `"safer_clopper_pearson_cal150"`)
- `"calibration_certified": true` (present on `"readme"`, `"tool"`, `"nlifever"`, `"summ"`, `"acl"`, and `"fever"` under `"safer_clopper_pearson_cal150"`)
- Final lines of the artifact text: `"benchmark": "acl"`, `"probability_length_rich"`, `"0.1"`, `"sealed_calibration"`, `"tested"`, `"accepted_count":`

## RECOMMENDATION
KEEP

## experiment_10018_v844_capstone.json

**NOT_REVIEWED_BUDGET**
