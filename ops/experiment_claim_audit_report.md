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
| CLAIM_SUPPORTED | 2 |
| NO_CLAIM | 2 |
| CANNOT_DETERMINE | 3 |

## experiment_9905_v836_readme_logits_c.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a blind logit-extraction and telemetry receipt artifact for a 300-item shard (`600:900`) making no comparative or evaluative scientific claim: no labels were accessed, the evaluator vault was not opened, no tokens were generated, no EBM was trained, and the delta-PRM metrics are explicitly marked diagnostic only. What would refute it as a valid extraction receipt would be incomplete or failed forward passes, non-null measurement errors, failed verification/cold-replay gates, numerical mismatches in the 30 raw float32 logit pair checks, or failed determinism qualification. In addition, the artifact text provided here is truncated mid-`phase_intervals_s` (omitting all top-level keys alphabetically after `phase_intervals_s`, the tail of `methodology`, 7 entries of `gate_check_summary`, and 297 entries of `per_unit_rows`); if any omitted summary/results section asserted a comparative empirical claim without labels or rival baselines, that claim would be unsupported.

## WAS THAT CHECKED
Yes for the visible receipt mechanics, and not verifiable here for the truncated fields. The visible artifact checks and records 600 attempted and 600 completed forward passes over 300 items (`600:900`), zero label access, unopened evaluator vault, zero generated tokens, `measurement_error: null`, passing `outside_checkout_cold_replay`, 100.0% `owned_statement_coverage`, and passing visible `gate_check_summary` entries (`ast_importers`, `owned_pytest`, `ruff`), while recording that the non-gating `health_run` (`repository_health`) timed out at 180s (`affects_gate: false`). The artifact text lacks the concrete numerical outcomes of the 30 raw float32 pair checks, the full text and result of `determinism qualification`, the elided `gate_check_summary` and `per_unit_rows` entries, and every top-level key after `phase_intervals_s` due to truncation. No comparative accuracy, generalization, or baseline comparison was checked, consistent with a zero-label extraction receipt.

## EVIDENCE
- `"honest_verdict": "complete_positive_v836_readme_logits_c"`
- `"inference_substrate": "live_gpu1_llama_cpp_qwen38_27b_pad512_no_generation"`
- `"inference_substrate_class": "model_load_no_generation"`
- `"item_count": 300`
- `"item_range": "600:900"`
- `"forward_count": 600`
- `"live_forward_count": 600`
- `"forward_calls_attempted": 600`
- `"forward_calls_completed": 600`
- `"generated_tokens": 0`
- `"label_access_count": 0`
- `"evaluator_vault_opened": false`
- `"measurement_error": null`
- `"small_ebm_training"`, `"performed": false`
- `"delta_prm_diagnostics"`, `"formula": "gain_t=-delta_nll_ctx_t; step_gain=mean(gain_t)"`, `"measured": true`, `"scope": "diagnostic only"`
- `"methodology": "Live GPU1 Qwen3.8-27B Q4_K_M teacher-forced Context+Question+Answer versus Question+Answer; 600 forwards, L_pad=512 with native memory_clear per pass, zero generation and label access. Float64 summary vectors and per-answer-token contrastive energy, NLL, entropy and UTF-8 byte traces. Thirty raw float32 pairs checked against in-memory logits with zero extra GPU passes; determinism qualification re...(546 chars)"`
- `"per_unit_rows"`, `"absolute_metric": 1.0`, `"item_id": "lettucedetect-readme:test:1463"`, `"selection_order": 600`, `"status": "completed"`, `"token_count": 72`
- `"outside_checkout_cold_replay"`, `"passed": true`
- `"owned_statement_coverage"`, `"percent_covered": 100.0`
- `"health_run"`, `"affects_gate": false`, `"failed": [ "repository_health" ]`, `"timed_out": true`

## RECOMMENDATION
KEEP

## experiment_9906_v836_readme_admission.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a dataset admission and integrity-verification receipt making no comparative, generalization, or efficacy claim; it lacks model inference, training, evaluator label access, and rival comparator arms by design. Treated solely as an operational admission receipt (that the pinned upstream manifests and 90 raw float32 dual-pass NPY pairs authenticate, independently reduce in float64 within 1e-12, and seal 900 items without opening labels), it would be refuted by any failed manifest or raw-pair authentication, any `max_abs_recompute_diff` or `max_abs_token_trace_recompute_diff` exceeding 1e-12, item or split counts not summing to 900, any nonzero label access or opened evaluator vault, or a failing owned gate or cold-replay verification.

## WAS THAT CHECKED
No comparative efficacy check was run because no comparative claim is made (comparator baselines, held-out label scoring, and model evaluation are absent by design). The operational admission preconditions were checked and recorded: authentication and label isolation in `preconditions_checked`, `evaluator_vault_opened`, and `label_access_count`; numerical recomputation across 90 raw pairs and 900 token traces in `max_abs_recompute_diff`, `max_abs_token_trace_recompute_diff`, `raw_npy_pairs_verified`, `token_trace_verified_count`, and `per_unit_rows`/`rows` (with 90 of the remaining rows elided in the summary); and code/replay gates in `gate_check_summary`, `outside_checkout_cold_replay`, and `verifier_check`. The separate non-gating repository-wide test run (`health_run`) timed out at 120s and is transparently reported as failed with `affects_gate` set to false.

## EVIDENCE
- `task_id`: `"exp9906-readme-admission"`
- `task_classification`: `"synthesis_only"`
- `honest_verdict`: `"complete_positive_v836_readme_admission"`
- `inference_substrate`: `"no_model_load_v836_readme_admission"`
- `inference_substrate_class`: `"no_model_load"`
- `operation`: `"authenticated_archived_tensor_reduction"`
- `model_invoked`: `false`
- `evaluator_vault_opened`: `false`
- `label_access_count`: `0`
- `training_started`: `false`
- `small_ebm_training`: `performed` is `false`
- `TokenHD_PALIMPSEST`: `diagnostic_only` is `true`, `efficacy_measured` is `false`, `gold_spans_accessed` is `false`
- `concor`: `"Contrastive Grounding Margin: mean(-delta_nll_ctx_t); diagnostic only"`
- `preconditions_checked`: `archived_raw_pairs_authenticated` is `true`, `evaluator_labels_unopened` is `true`, `exact_900_item_coverage` is `true`, `public_seal_authenticated` is `true`
- `raw_npy_pairs_verified`: `90`, `item_count`: `900`, `token_trace_verified_count`: `900`, `readme_admission_ready_score`: `1`
- `max_abs_recompute_diff`: `0.0`, `max_abs_token_trace_recompute_diff`: `0.0`
- `outside_checkout_cold_replay`: `passed` is `true`
- `verifier_check`: `passed` is `true`, `flagged_count` is `0`
- `health_run`: `affects_gate` is `false`, `failed` contains `"repository_health"`, `timed_out` is `true`

## RECOMMENDATION
KEEP

## experiment_9907_v836_readme_prospective_energy.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
The experiment asserts an overall positive outcome (`honest_verdict = "complete_positive_v836_readme_prospective_static"`) for its prospective static energy-based hallucination detection evaluation across 16 arms on the `lettucedetect-readme` corpus.

## WHAT WOULD REFUTE IT
The `complete_positive_v836_readme_prospective_static` verdict would be refuted or shown overstated if any of the following appeared in the complete artifact:
1. The cheapest serious non-energy rival already in the 16-arm suite (`probability_length_rich`), or the trivial `length_only` baseline, ties or beats `combined_rich` and the energy arms (`localized_contrastive_energy`, `kan_tsl_energy`, `svgp_kan_energy`, `legacy_raw_energy`) on the primary held-out `test300` discriminative, calibration, or selective-risk metrics.
2. The decision gates producing `complete_positive_v836_readme_prospective_static` cannot meaningfully fail (for example, if they rely on CRC `certified: true` in `eclosure_cal240_summary`, which already passes for every visible weak/transfer arm including `energy_donor` and `frozen_fever_localized_transfer`, or if they score `cal240` rather than a genuinely untouched `test300` split).
3. Overlap or leakage exists between `train360_fit`, `cal240_certification`, and the `test300` evaluation set, or between the pre-extracted static features (`no_model_load_v836_readme_prospective_static`) and held-out labels.
4. Excluded/invalid rows or missing keys distort the primary summary metrics, or the primary `test300` rows contradict the `complete_positive` token.

## WAS THAT CHECKED
No — the provided artifact is truncated mid-JSON inside `eclosure_cal240_summary.arms.frozen_general_localized_transfer` before the evidence needed to check any of the above appears. Specifically, the excerpt lacks:
- The `honest_verdict` block, the explicit text of the claim, and the gate definitions showing how `complete_positive_v836_readme_prospective_static` is computed and whether it could have failed.
- All primary held-out `test300` metrics (discrimination, risk-coverage, token localization performance, paired deltas, and row-level validity flags).
- The remaining 12 of 16 arms in `eclosure_cal240_summary` — including `probability_length_rich`, `length_only`, `localized_contrastive_energy`, `kan_tsl_energy`, `svgp_kan_energy`, and `legacy_raw_energy`.
- Any `test300` phase in `access_audit` (which only logs `train360_fit`, `all_heads_and_choices_frozen`, and `cal240_certification`, with most `label_item_ids` elided), as well as provenance for the static pre-extracted features (`MODEL_SPECS` is empty).

The only complete result sections in the excerpt (`cfc_pac_cal240_summary` and `citeguard_fdr_cal240_summary`) are explicitly marked `diagnostic_only: true` and `target_certificate_claimed: false`, with `certified: false` across every group in `cfc_pac_cal240_summary` and `guarantee_established: false` across every arm and token arm in `citeguard_fdr_cal240_summary`. Notably, in the visible `cfc_pac_cal240_summary` diagnostic, `probability_length_rich` achieves 0 errors across all three length groups (`18/0`, `25/0`, `18/0`), matching `combined_rich` (`18/0`, `23/0`, `23/0`) on error count and outperforming standalone energy arms (`localized_contrastive_energy` has 3 errors in `medium`; `kan_tsl_energy` has 3 in `medium` and 1 in `short`; `svgp_kan_energy` has 2 in `medium`), making inspection of the truncated primary `test300` comparison against `probability_length_rich` essential before accepting a `complete_positive` verdict.

## EVIDENCE
- `"MODEL_SPECS": []`, `"arm_count": 16`, `"cal240_touched_before_pure_cert": false`
- In `"access_audit"`: `"phase": "train360_fit"`, `"phase": "all_heads_and_choices_frozen"`, `"cal240_touched_before_cert": false`, `"phase": "cal240_certification"`, with elided `"label_item_ids"` entries such as `"lettucedetect-readme:train:15959"` and `"lettucedetect-readme:train:18732"`.
- In `"cfc_pac_cal240_summary"`: `"diagnostic_only": true`, `"target_certificate_claimed": false`, and `"certified": false` across all 16 arms and all `"long"`, `"medium"`, `"short"` groups.
- In `"cfc_pac_cal240_summary"`, `"probability_length_rich"` reports `"candidate_accepted_count": 18` / `"errors": 0` / `"upper_risk": 0.20344857403632768` (`"long"`), `"candidate_accepted_count": 25` / `"errors": 0` / `"upper_risk": 0.15106595609347043` (`"medium"`), and `"candidate_accepted_count": 18` / `"errors": 0` / `"upper_risk": 0.20344857403632768` (`"short"`), compared to `"combined_rich"` (`"candidate_accepted_count": 18` / `"errors": 0` in `"long"`, `"candidate_accepted_count": 23` / `"errors": 0` / `"upper_risk": 0.1630701146234546` in `"medium"` and `"short"`) and `"localized_contrastive_energy"` (`"candidate_accepted_count": 24`, `"errors": 3`, `"upper_risk": 0.3407106499032895` in `"medium"`).
- In `"citeguard_fdr_cal240_summary"`: `"diagnostic_only": true`, `"target_certificate_claimed": false`, `"guarantee_established": false`, `"family_size": 300`, `"threshold": 0.01652892561983471` (`"combined_rich"` `"test300_bh"`), `"threshold": 0.008264462809917356` (`"localized_contrastive_energy"` and `"probability_length_rich"` `"test300_bh"`), and `"threshold": null` across all `"test300_by"` and `"token_arms"` (`"token_combined"`, `"token_contrastive_energy"`, `"token_prob_entropy"`).
- In `"eclosure_cal240_summary"`: `"conditional_accepted_risk_certificate": false`, `"strict_improvement_guaranteed": false`, `"strictly_enlarged_action": false`, `"certified": true` across all four complete visible arms (`"combined_rich"` `"accepted_count": 135` / `166` / `213`, `"energy_donor"` `"accepted_count": 51` / `116` / `191`, `"frozen_dialogue_localized_transfer"` `"accepted_count": 61` / `129` / `201`, `"frozen_fever_localized_transfer"` `"accepted_count": 55` / `101` / `184`), ending at `"frozen_general_localized_transfer"` `"algorithm": "Algorithm 1, Eq3.4-3.7"`.

## RECOMMENDATION
NARROW_CLAIM

## experiment_9908_v836_readme_shifted_self_learning.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
Under prequential domain-shift adaptation from HaluEval/summarization to `lettucedetect-readme` on STREAM360 (with TEST300 blinded), the adaptive localized-energy and KAN learners yield an honest null (`complete_null_v836_readme_shifted_learning`) because they fail to beat the probability-and-length adaptive baseline despite genuinely adapting beyond the frozen prior.

## WHAT WOULD REFUTE IT
The null verdict would be refuted by the artifact's own data if (a) `adaptive_localized_energy` or `adaptive_kan_tsl_refit` achieved a lower Brier score on comparable post-feedback blocks (2 through 12) than the strongest comparator `adaptive_probability_length_rich`, (b) the null were an artifact of a broken/non-updating learner (failed optimization or no improvement over `frozen_summ_prior`) rather than a genuine loss to a stronger rival, (c) shadow diagnostics interfered with learner predictions or updates, or (d) fields in the truncated tail after `gate_check_summary` (such as row-level validity flags, per-block Brier breakdowns, or unblinding of TEST300) contradicted the summary table or the pre-pass null verdict.

## WAS THAT CHECKED
Yes, across the visible primary comparison, adaptation logs, and non-interference receipts, with a truncation caveat on trailing keys:
1. **Could it have failed / genuine chance to win:** Checked in `block_acceptance_summary` and `comparable_blocks_2_through_12_brier`. Both `adaptive_localized_energy` and `adaptive_kan_tsl_refit` successfully optimized and accepted updates on block 0 and reduced blocks 2–12 Brier from `0.4403` (`frozen_summ_prior`) to `0.1467` and `0.1506` respectively, also beating `adaptive_scale_bias` (`0.2732`) and `legacy_1d_adaptive_kan_tsl` (`0.2761`). The null is not due to dead optimization or degenerate prevalence (`stream_prevalence` is `0.5`).
2. **Oracle, leakage, and scope:** Checked. `verifier_is_oracle` is false (pre-pass); feedback is strictly prequential with delayed block release (`prior_residual_support` increments `0`, `30`, `60`; `online_prediction_seal.json` is recorded); `claim_scope` explicitly limits the result to descriptive STREAM360 adaptation with TEST300 blinded; `current_work_receipts` explicitly discloses cached-feature logistic updates with no model load; and all shadow tracks confirm non-interference with identical `learner_state_hash_before` and `learner_state_hash_after` and explicit `HONEST_HEURISTIC` / `target_certificate_claimed: false` flags.
3. **Real rival:** Checked in `comparable_blocks_2_through_12_brier`. The strong non-energy rival `adaptive_probability_length_rich` (`0.1083`) decisively beats `adaptive_localized_energy` (`0.1467`) and `adaptive_kan_tsl_refit` (`0.1506`), corroborated early in the stream by `v828_shadows` (`bandit`) selecting `adaptive_probability_length_rich` from past cumulative Brier at blocks 1 and 2.
4. **Which rows count / missing checks due to truncation:** `block_count` (`12`), `completed_blocks` (`12`), and `block_size` (`30`) confirm full 360-item completion, with block 1 (zero prior target feedback) excluded from `comparable_blocks_2_through_12_brier`. However, the artifact excerpt elides 57 of 60 `block_acceptance_summary` entries and 9 of 12 blocks in each shadow trace, and truncates mid-entry inside `gate_check_summary`, so trailing fields (per-block Brier tables, paired uncertainty intervals, row-level validity flags, and the JSON's own `honest_verdict` field) are absent from the visible text and rely on the mechanical pre-pass notes.

## EVIDENCE
- `"claim_scope": "descriptive prequential STREAM360 shift adaptation only; TEST300 remains blinded"`
- `"comparable_blocks_2_through_12_brier"`
- `"adaptive_probability_length_rich": 0.10832216845628505`
- `"adaptive_localized_energy": 0.14667023696253467`
- `"adaptive_kan_tsl_refit": 0.1506338768995593`
- `"adaptive_scale_bias": 0.2731561706963232`
- `"legacy_1d_adaptive_kan_tsl": 0.2760719512136014`
- `"frozen_summ_prior": 0.4403224413502808`
- `"block_count": 12`, `"block_size": 30`, `"completed_blocks": 12`
- `"arm": "adaptive_localized_energy"`, `"before_loss": 1.8105869083541941`, `"after_loss": 0.3016728092448103`, `"accepted": true`, `"optimizer_success": true`, `"training_support": 30`
- `"arm": "adaptive_kan_tsl_refit"`, `"after_loss": 0.12076604703173038`
- `"source_domain": "HaluEval/summarization"`, `"target_domain": "lettucedetect-readme independent grounded contexts"`, `"stream_prevalence": 0.5`
- `"selected_from_past": "adaptive_probability_length_rich"`
- `"affects_predictions": false`, `"affects_updates": false`, `"non_interfering": true`
- `"learner_state_hash_before": "sha256:6f022b9869923baae40e9810c86bf8be462531f32c537b50e2a8f906a955bf2d"`, `"learner_state_hash_after": "sha256:6f022b9869923baae40e9810c86bf8be462531f32c537b50e2a8f906a955bf2d"`
- `"inference_substrate": "no_model_load_v836_readme_shifted_learning"`, `"operation": "delayed_cached_feature_logistic_updates"`, `"model_invoked": false`
- `"crash_recovery_exit_73_verified": true`, `"crash_recovery_max_abs_diff": 0.0`

## RECOMMENDATION
KEEP

## experiment_9909_v836_readme_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
The v836 README grounded-answer faithfulness decision audit yields a complete null result (`complete_null_v836_readme_decision_audit`, `independent_generalization_score: 0`), showing no qualifying gain over the fair comparator (`probability_length_rich`).

## WHAT WOULD REFUTE IT
Either (1) `combined_rich`—which achieves non-zero certified test-set acceptance at risk targets `0.2` and `0.4`—or another unseen arm beating the declared fair comparator (`probability_length_rich`) under the experiment's paired bootstrap decision rule (`authenticated_document_paired_bootstrap`) with confidence intervals excluding zero, contradicting the `complete_null_v836_readme_decision_audit` verdict; or (2) a defect in the decision gate, row filtering/validity handling, or comparator computation that prevented a positive result from ever being registered. The provided excerpt lacks the `probability_length_rich` arm, all arms alphabetically after `frozen_gsmplus_localized_transfer`, the paired bootstrap comparison tables/CIs, the decision-gate criteria and verdict derivation, and any top-level sections after `lane_a_certification_test300` (including row-validity metadata and source-split provenance).

## WAS THAT CHECKED
No. The artifact JSON is truncated mid-object inside `lane_a_certification_test300.arms.frozen_gsmplus_localized_transfer.SCRC_hoeffding."0.2"`. While the visible portion shows that `verifier_is_oracle` is `false`, that test labels were opened after authentication (`authentication_monotonic_timestamp_ns` < `label_open_monotonic_timestamp_ns`), that `energy_donor` and four `frozen_*_localized_transfer` arms all produce zero accepted items (`accepted_count: 0`, `certified: false`), and that `final_artifact_checks` (`cold_replay`, `verifier_check`, `row_lint`) passed, `combined_rich` itself is NOT null in `lane_a_certification_test300` (it certifies `155/300` items at `10.97%` error for target `0.2` under `SAFER_clopper_pearson` and `147/300` at `10.20%` error under `SCoRE_betting_evalues`). Determining whether the headline null verdict is backed by the data therefore depends critically on inspecting the missing `probability_length_rich` comparator arm, the missing `authenticated_document_paired_bootstrap` deltas/CIs, the missing decision criteria, and any remaining rows or lanes cut off by truncation.

## EVIDENCE
- `"honest_verdict": "complete_null_v836_readme_decision_audit"`
- `"independent_generalization_score": 0`
- `"fair_comparator": "probability_length_rich"`
- `"verifier_is_oracle": false`
- `"operation": "authenticated_document_paired_bootstrap"`
- `"bootstrap_draws": 10000`
- `"bootstrap_tail": 0.025`
- `"authentication_monotonic_timestamp_ns": 1913504264676462`
- `"label_open_monotonic_timestamp_ns": 1913504277307852`
- `"lane_a_certification_test300"` -> `"combined_rich"` -> `"SAFER_clopper_pearson"` -> `"0.2"`: `"accepted_count": 155`, `"accepted_coverage": 0.5166666666666667`, `"accepted_error": 0.10967741935483871`, `"certified": true`
- `"lane_a_certification_test300"` -> `"combined_rich"` -> `"SCoRE_betting_evalues"` -> `"0.2"`: `"accepted_count": 147`, `"accepted_coverage": 0.49`, `"accepted_error": 0.10204081632653061`, `"certified": true`
- `"energy_donor"`, `"frozen_dialogue_localized_transfer"`, `"frozen_fever_localized_transfer"`, `"frozen_general_localized_transfer"`, `"frozen_gsmplus_localized_transfer"`: `"accepted_count": 0`, `"certified": false`
- `"final_artifact_checks"`: `"name": "row_lint"`, `"passed": true`; `"name": "verifier_check"`, `"passed": true`

## RECOMMENDATION
KEEP

## experiment_9910_v836_readme_complete_cost.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
The experiment claims a complete positive result for v836 complete-cost readiness on the readme benchmark (`complete_positive_v836_readme_complete_cost`, with `adaptation_cost_ready_score = 1` across 12 completed blocks).

## WHAT WOULD REFUTE IT
1. Could it have failed: `adaptation_cost_ready_score = 1` or `complete_positive_v836_readme_complete_cost` being true by construction (for example, lacking a binding cost/latency ceiling or predictive-performance gate that could fail), total or guard overhead exceeding a declared budget, or any `v834`/`v835`/`v836` guard track mutating predictions or learner state.
2. What did the model see: the primary evaluation metrics behind the verdict being computed in-sample on `released TRAIN360 only` rather than strictly prequentially or on held-out items, or blocks 3–11 (currently elided) failing gates or showing degraded performance.
3. What would a real rival do: the adaptive v836 method tying or losing to a frozen baseline or a cheaper primary arm (the shadow formulas reference six frozen/current primary arms, including `adaptive_kan_tsl_refit` and `adaptive_probability_length_rich`) once the 5.15s learning cost and 0.39s guard overhead are accounted for.
4. Which rows count: invalid, skipped, or unmeasured rows/tracks (such as `mig` or `paraphrase`, which have `measured: false`) being silently treated as passing or read as zero in the verdict calculation.

## WAS THAT CHECKED
No. The artifact text is truncated mid-key inside `adaptation_guard_overhead.guard_tracks.v834` (ending at `"learner_stat`), cutting off everything alphabetically after `adaptation_guard_overhead`. As a result, the artifact lacks the `honest_verdict` block and pass/fail criteria, the definition and computation of `adaptation_cost_ready_score`, all primary and comparator arm performance metrics, cost thresholds, dataset split / held-out evaluation details, row-level validity flags, and the `v834`/`v835`/`v836` guard-track records. Even in the visible `causal_shadows` section, 9 of 12 blocks are elided per track, and every visible shadow track is explicitly a non-interfering diagnostic heuristic rather than the evaluated method or decision gate.

## EVIDENCE
- `"adaptation_cost_ready_score": 1`, `"complete_clock_s": 5.550708847999999`, `"completed_blocks": 12`
- `"component_clocks_s"` values: `"learning": 5.150525038`, `"causal_shadows": 0.246783805`, `"v835": 0.1020096`, `"v836": 0.026538327`, `"v834": 0.018952395`, `"preparation": 0.005899683`
- `"v825_shadows"` through `"v836_shadows_summary"` report `"affects_predictions": false`, `"affects_updates": false`, `"non_interfering": true`, `"learner_state_hash_before": "sha256:a3c2a775d1cf6b33eb0be51ff7854400aaa4a2c16f0762b2705328c678991132"`, and `"learner_state_hash_after": "sha256:a3c2a775d1cf6b33eb0be51ff7854400aaa4a2c16f0762b2705328c678991132"`
- Every visible shadow `"trace"` includes `"... 9 more entries elided ..."`
- Visible shadow fields include `"methodology": "HONEST_HEURISTIC: cached causal proxies; no paper reproduction or unconditional certificate"`, `"labels_from": "released TRAIN360 only"`, `"measured": false` (in `"mig"` and `"paraphrase"`), `"null_assumption_verified": false`, and `"target_certificate_claimed": false`
- The artifact terminates inside `"guard_tracks"` -> `"v834"` at `"learner_stat`

## RECOMMENDATION
ADD_MISSING_CONTROL

## experiment_9911_v836_readme_rust_parity.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
The compiled Rust scorer binary (`contrastive_energy_9911`, with zero unsafe blocks) achieves float64 numerical parity and 100% decision agreement with the Python reference pipeline across all 900 items (TRAIN360, CAL240, TEST300), 16 item heads, and 3 token heads, with a descriptive 1.80x single-batch CPU speedup.

## WHAT WOULD REFUTE IT
Any of the following observations would falsify the parity claim: (1) `decision_agreement_rate` or any per-head `agreement_rate` falling below `1.0`; (2) `max_abs_prob_diff_all_heads`, `max_abs_token_score_diff`, or any head/split `max_abs_score_diff` diverging beyond float64 rounding tolerance; (3) the Rust binary failing to execute (`exit_code != 0` or `passed: false`) or echoing Python outputs verbatim (identically zero floating-point residuals across all heads, which would indicate a non-independent check); (4) missing splits, dropped items, or mismatched aggregation between `parity_breakdown` and top-level summary metrics; or (5) decision-flipping rank discrepancies on the downstream conformal/BH/BY/e-Closure procedures. The artifact lacks top-level per-procedure parity tables (for SCRC/SAFER/SCoRE, FST-CP, CFC-PAC, CiteGuard BH/BY, and e-Closure individually), un-reconstructed upstream null arrays where upstream omitted them, and un-elided visibility into 14 of 17 `gate_check_summary` entries and `per_unit_rows.json`.

## WAS THAT CHECKED
Yes, for the core numerical and decision parity claim. The artifact records execution of the compiled Rust release binary (`rust_evaluation` in `current_work_receipts`, `exit_code: 0`, `passed: true`, `wall_time_s: 0.7161410860717297`) against the Python reference across all 19 heads (`head_count: 16` item heads plus `token_head_count: 3` token heads) and all 3 splits (`CAL240`: 240, `TEST300`: 300, `TRAIN360`: 360; total `item_count: 900`, matching `per_unit_rows.row_count: 900`). Independent floating-point execution is evidenced by varying sub-`1e-14` score residuals across every head and split (`8.33e-17` to `1.17e-15`) and by a non-zero `max_abs_rank_diff` of `0.008264462809917439` (one `1/121` survival-rank tie step) on `kan_tsl_energy` and `svgp_kan_energy`, which nonetheless produced zero decision disagreements (`agreement_rate: 1.0` on every head, `decision_agreement_rate: 1.0` overall). Top-level `max_abs_prob_diff_all_heads`, `max_abs_token_score_diff`, and `observed_speedup_ratio` match the underlying `parity_breakdown` and batch timing values exactly, and `timing_scope` explicitly restricts timing to descriptive single-batch CPU execution. No model weights are loaded and no generalization claim is made (`inference_substrate_class: "no_model_load"`, `label_access_count: 0`, `verifier_is_oracle: false`). Two boundaries are explicitly noted in the artifact rather than hidden: `cargo_clippy_passed` and `cargo_test_passed` are milestone-scoped under `gate_policy: "current_milestone_only_v1"` while workspace-wide `health_run` checks (`historical_workspace_fmt`, `historical_library_clippy`, `historical_cargo_test`, `repository_health`) failed with `affects_gate: false`; and per-procedure downstream parity details are not broken out in the top-level JSON (covered instead by `decision_agreement_rate`, `per_unit_rows`, and `owned_pytest`).

## EVIDENCE
- `honest_verdict`: `"complete_positive_v836_readme_rust_parity"`, `verdict_class`: `"positive"`, `readme_rust_parity_ready_score`: `1`, `verifier_is_oracle`: `false`, `inference_substrate_class`: `"no_model_load"`, `label_access_count`: `0`
- `current_work_receipts`: `operation`: `"f64_item_token_parity"`, `name`: `"rust_evaluation"`, `exit_code`: `0`, `passed`: `true`, `wall_time_s`: `0.7161410860717297`
- `item_count`: `900`, `head_count`: `16`, `token_head_count`: `3`, `per_unit_rows`: `row_count`: `900`, `CAL240`: `item_count`: `240`, `TEST300`: `item_count`: `300`, `TRAIN360`: `item_count`: `360`
- `decision_agreement_rate`: `1.0`, `max_abs_prob_diff_all_heads`: `1.1657341758564144e-15`, `max_abs_token_score_diff`: `2.220446049250313e-16`
- `parity_breakdown`: `frozen_summ_combined_transfer` (`agreement_rate`: `1.0`, `max_abs_score_diff`: `1.1657341758564144e-15`), `token_combined` (`agreement_rate`: `1.0`, `max_abs_score_diff`: `2.220446049250313e-16`), `token_contrastive_energy` (`agreement_rate`: `1.0`, `max_abs_score_diff`: `1.1102230246251565e-16`), `token_prob_entropy` (`agreement_rate`: `1.0`, `max_abs_score_diff`: `2.220446049250313e-16`)
- `kan_tsl_energy`: `agreement_rate`: `1.0`, `max_abs_rank_diff`: `0.008264462809917439`, `max_abs_score_diff`: `3.885780586188048e-16`; `svgp_kan_energy`: `agreement_rate`: `1.0`, `max_abs_rank_diff`: `0.008264462809917439`, `max_abs_score_diff`: `8.881784197001252e-16`
- `python_batch_ms`: `857.0754600223154`, `rust_batch_ms`: `476.277017`, `observed_speedup_ratio`: `1.7995314269433147`, `timing_scope`: `"single CPU scoring batch, excluding JSON IO/process startup; descriptive only"`
- `rust_unsafe_blocks_count`: `0`, `cargo_clippy_passed`: `true`, `cargo_test_passed`: `true`, `gate_policy`: `"current_milestone_only_v1"`, `health_run`: `affects_gate`: `false`, `failed`: `"historical_workspace_fmt"`, `"historical_library_clippy"`, `"historical_cargo_test"`, `"repository_health"`

## RECOMMENDATION
KEEP

## experiment_9912_v836_capstone.json

**NOT_REVIEWED_BUDGET**
