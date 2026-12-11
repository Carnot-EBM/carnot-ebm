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
| NO_CLAIM | 3 |
| CANNOT_DETERMINE | 3 |
| SKIPPED_ALREADY_FLAGGED | 1 |

## experiment_10068_v848_ai2science_admission.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a scaffolding and dataset-admission receipt artifact (`synthesis_only`, label-free) making no comparative, generalization, or scientific-efficacy claim. Treated purely as an operational admission receipt, readiness would be refuted by dataset or replay integrity failures—such as nonzero NaN/Inf/duplicate counts, nonzero recomputation diffs, unverified raw logit pairs, accidental label access or opening of the evaluator vault, or a failing milestone gate check. The artifact does not include labeled evaluation, baseline comparator arms, runtime configuration perturbations, or conformal coverage checks, and would not support any efficacy or generalization claim.

## WAS THAT CHECKED
Operational admission and integrity checks: yes, across the top-level integrity counters (`admitted_item_count`, `split_counts`, `duplicate_item_id_count`, `nan_count`, `inf_count`, `max_abs_recompute_diff`, `raw_pair_count`, `verified_raw_pair_count`, `evaluator_vault_opened`, `evaluator_vault_unopened`, `label_access_count`), the verified raw-pair records in `per_unit_rows` and `rows` (with 89 entries elided in the summary view), `owned_statement_coverage`, and `gate_check_summary` (with 7 entries elided in the summary view). Note that `health_run` timed out on `repository_health`, which is explicitly non-gating (`affects_gate: false`) under `gate_policy: "current_milestone_only_v1"`. Comparative scientific efficacy, baseline rivals, configuration perturbation, and conformal coverage were not checked and are explicitly marked unmeasured.

## EVIDENCE
- `"task_id": "exp10068-ai2science-admission"`
- `"task_classification": "synthesis_only"`
- `"honest_verdict": "complete_positive_v848_ai2science_admission"`
- `"verdict_class": "positive"`
- `"ai2science_admission_ready_score": 1`
- `"scientific_efficacy_measured": false`
- `"configuration_perturbation_measured": false`
- `"conformal_coverage_measured": false`
- `"runtime_configuration_count": 1`
- `"evaluator_vault_opened": false`
- `"evaluator_vault_unopened": true`
- `"label_access_count": 0`
- `"inference_substrate": "cpu_authenticated_frozen_logits_float64_reduction"`
- `"inference_substrate_class": "no_model_load"`
- `"inference_invoked": false`
- `"admitted_item_count": 900`
- `"duplicate_item_id_count": 0`
- `"nan_count": 0`
- `"inf_count": 0`
- `"max_abs_recompute_diff": 0.0`
- `"raw_pair_count": 90`
- `"verified_raw_pair_count": 90`
- `"verifier_is_oracle": false`
- `"gate_policy": "current_milestone_only_v1"`
- `"affects_gate": false`
- `"percent_covered": 100.0`

## RECOMMENDATION
KEEP

## experiment_10069_v848_ai2science_prospective_energy.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
The pre-pass verdict token `complete_positive_v848_ai2science_prospective_static` claims a complete positive result for CPU-fitted selectors in a prospective static AI2 Science evaluation, but the artifact is truncated before any claim text, verdict criteria, or evaluation metrics appear.

## WHAT WOULD REFUTE IT
The claim would be refuted if: (1) the `complete_positive` verdict is driven only by a readiness or pipeline-completion flag (such as `ai2science_static_predictions_ready_score == 1`) rather than a falsifiable comparative test; (2) the method under test ties or loses to a cheap serious baseline (`cgm_prob_control`, `legacy_raw_energy`, `length_only`, or any arm truncated after `length_only`) on held-out risk-coverage or accuracy metrics; (3) the claimed selector fails to achieve target risk control or fails out of sample (note that `cgm_semantic_energy` already gets `threshold: null` at target `0.1` in `bbcrc_calibration_summary`); (4) metrics reported as prospective/generalization were actually computed on `TRAIN360` or `CAL240` data already used to fit or calibrate the thresholds; or (5) invalid rows or missing metric keys distort the headline aggregation. The provided artifact text lacks all keys alphabetically after `bbcrc_calibration_summary` (including evaluation results, baseline comparisons, row-level validity flags, prospective test outcomes, and the `honest_verdict` derivation) as well as the remainder of `bbcrc_calibration_summary` after `length_only`.

## WAS THAT CHECKED
No — it cannot be verified from this truncated artifact. The visible portion checks only that `TRAIN360` parameter fitting did not access `CAL240` (`access_audit` logs `TRAIN360`, `parameters_frozen` with `cal240_accessed: false`, and `CAL240`) and reports BB-CRC and RBWA-CRC calibration grids on `CAL240` for the first 13 arms under `bbcrc_calibration_summary`, each with `target_certificate_claimed: false`. There is no test or prospective evaluation phase recorded in `access_audit`, and the JSON cuts off mid-number inside `bbcrc_calibration_summary.length_only` (`"threshold": 0.49329206412831`), omitting the rest of the arms, all comparative performance metrics, validity flags, and the logic that emitted `complete_positive_v848_ai2science_prospective_static`.

## EVIDENCE
- `"MODEL_SPECS": []`
- `"phase": "TRAIN360"`
- `"phase": "parameters_frozen"`
- `"cal240_accessed": false`
- `"phase": "CAL240"`
- `"ai2science_static_predictions_ready_score": 1`
- `"bbcrc_calibration_summary"`
- `"risk_scope": "Unconditional error with zero loss on abstention"`
- `"target_certificate_claimed": false`
- `"cgm_prob_control"`
- `"cgm_semantic_energy"`
- `"combined_rich"`
- `"kan_tsl_energy"`
- `"legacy_raw_energy"`
- `"length_only"`
- `"threshold": null`
- `"threshold": 0.49329206412831`

## RECOMMENDATION
NARROW_CLAIM

## experiment_10070_v848_ai2science_shifted_self_learning.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This artifact is a prospective sealing and readiness receipt (`null_prospective_online_predictions_sealed_test300_unopened`, `verdict_class: "null"`, `ai2science_online_predictions_ready_score: 1`) rather than a comparative efficacy claim: the 300-item held-out evaluation vault remains unopened (`evaluator_vault_opened: false`), all shadow monitors disclaim formal guarantees (`formal_guarantee_claimed: false`), and no arm is claimed to win. What would falsify the procedural sealing receipt itself is any held-out or calibration label leakage (`evaluator_vault_opened: true`, `test_label_access_count > 0`, or `calibration_label_access_count > 0`), non-deterministic crash recovery (`crash_recovery_max_abs_diff > 0.0` or a failed `resume` receipt), shadow interference with predictions or updates (`shadow_non_interference_max_abs_diff > 0.0` or any shadow reporting `non_interfering: false`, `affects_predictions: true`, or `affects_updates: true`), or a positive efficacy verdict asserted despite the `TRAIN360` online rows showing frozen priors outperforming all adaptive arms. Note that this artifact lacks any held-out `TEST300` evaluation metrics (by design, as the vault is unopened) and lacks a passing repo-wide `repository_health` run (which timed out at 120s and is marked non-gating).

## WAS THAT CHECKED
Yes, for every procedural invariant of the receipt:
- Vault and label isolation are tracked explicitly via `evaluator_vault_opened`, `test_label_access_count`, `calibration_label_access_count`, and `training_label_access_count`.
- Crash-and-resume determinism was tested via three subprocess receipts (`full`, `crash` exiting `73`, and `resume` exiting `0`) with `crash_recovery_max_abs_diff` recorded as `0.0`.
- Shadow non-interference was checked across all nine shadow traces (`bb_crc`, `bcea`, `care`, `csa`, `ctrc`, `e_gai`, `pace`, `scrc_i`, `slice`) with `shadow_non_interference_max_abs_diff` recorded as `0.0` and every shadow reporting `affects_predictions: false`, `affects_updates: false`, and `non_interfering: true`.
- Descriptive online prequential scores across all 12 blocks (360 items) are logged in `prior_comparison_summary` and `per_unit_rows`, where the frozen priors (`frozen_from_mmlupro`, `frozen_from_truthfulqa`) beat both unregularized spline refits and KAN-CL on Brier and logloss—fully consistent with `verdict_class: "null"`.
- Held-out `TEST300` performance was intentionally not checked here because the vault has not yet been opened, and the non-gating `repository_health` suite timed out (`wall_time_s: 120.05`, `affects_gate: false`), while owned checks (`owned_pytest`, `coverage_combine`, `ruff`) passed with `100.0%` owned statement coverage.

## EVIDENCE
- `honest_verdict`: `"null_prospective_online_predictions_sealed_test300_unopened"`, `verdict_class`: `"null"`, `ai2science_online_predictions_ready_score`: `1`
- `evaluator_vault_opened`: `false`, `test_item_count`: `300`, `test_label_access_count`: `0`, `calibration_label_access_count`: `0`, `training_label_access_count`: `360`, `stream_item_count`: `360`, `block_count`: `12`
- `online_predictions_reference` (`"sha256:10796b16c36b8e98de4d5636853b07f513a2ae16e4d48fe139e1d449f8762988"`) and `online_seal_reference` (`"sha256:61c03548fa527ef905a7a6e163237771efac33017872000e99845a6472055428"`)
- `crash_recovery_exit_code`: `73`, `crash_recovery_max_abs_diff`: `0.0`, `crash_recovery_receipts` (`"full"` `passed`: `true`, `"crash"` `exit_code`: `73`, `"resume"` `passed`: `true`)
- `shadow_non_interference_max_abs_diff`: `0.0`, `affects_predictions`: `false`, `affects_updates`: `false`, `formal_guarantee_claimed`: `false`, `non_interfering`: `true`
- `verifier_is_oracle`: `false`, `inference_substrate`: `"deterministic_cpu_cached_logit_spline_adaptation"`, `inference_substrate_class`: `"no_model_load"`, `inference_invoked`: `false`, `weights_loaded_for_inference`: `false`
- `prior_comparison_summary`: `"frozen_from_mmlupro"` (`brier`: `0.25053078057566847`, `logloss`: `0.6942521570061428`, `n`: `360`), `"frozen_from_truthfulqa"` (`brier`: `0.2840235924308982`, `logloss`: `0.7684993123014437`, `n`: `360`), `"spline_refit_from_mmlupro"` (`brier`: `0.2912219447961099`, `logloss`: `0.8867553238333303`, `n`: `360`), `"kan_cl_from_mmlupro"` (`brier`: `0.2920320805890886`, `logloss`: `0.8904931833967361`, `n`: `360`), `"spline_refit_from_truthfulqa"` (`brier`: `0.2995336375791299`, `logloss`: `0.913652948627441`, `n`: `360`), `"kan_cl_from_truthfulqa"` (`brier`: `0.30114179811083`, `logloss`: `0.920421739056018`, `n`: `360`)
- `health_run`: `affects_gate`: `false`, `failed`: `["repository_health"]`, `timed_out`: `true`; `gate_policy`: `"current_milestone_only_v1"`; `owned_statement_coverage` `percent_covered`: `100.0`

## RECOMMENDATION
KEEP

## experiment_10071_v848_ai2science_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
The mechanical pre-pass reports a null verdict (`honest_verdict = "null"`), matching the visible `combined_rich` versus `probability_length_rich` null fusion contrast and disclaimed risk/evidence certificates, while the artifact's own headline and verdict fields are cut off by truncation.

## WHAT WOULD REFUTE IT
Any of the 66 Holm-adjusted tests (`holm_family_size: 66`) showing `holm_reject: true` with a genuine improvement over a serious baseline, or any arm achieving certified non-trivial coverage under controlled risk, would refute an overall null claim; conversely, any positive comparative or certificate claim in the truncated verdict/summary text, or hidden row-validity exclusions, would make the headline overstated or contradicted by the visible `result: "null"` and `target_certificate_claimed: false` rows. In addition, the visible `acceptance_contrast` and `bcea_three_way_summary` acceptance counts are all zero (`0` accepted items), so refutation of the null on acceptance contrast could not occur there and depends on inspecting the full discrimination/calibration contrast table (all 66 tests) and the full 26-arm conformal/tail-risk audit.

## WAS THAT CHECKED
No, only partially, because the provided artifact JSON is truncated mid-value inside the third arm (`cgm_prob_control`) of `conformal_and_tail_risk_audit_summary`. In the visible portion, 2 of the 66 Holm-family tests (`combined_rich` vs `probability_length_rich` on `auroc` and `brier` over 10,000 bootstrap draws on `independent TEST300 question`) gave refutation a genuine chance to happen and honestly returned `"null"` (`holm_reject: false`), and the visible `bcea_three_way_summary` and `conformal_and_tail_risk_audit_summary` entries explicitly disclaim certificates, evidence acquisition, and sampling assumptions. However, the excerpt lacks: (1) the artifact's own top-level headline, verdict, and validity-flag sections alphabetically after `conformal_and_tail_risk_audit_summary`; (2) the other 64 of 66 tests in the Holm family, even though `bcea_three_way_summary` shows large raw error-rate differences between abstained and escalated subsets on arms like `gsmplus_localized_transfer` (0.4458 vs 0.7167) and `readme_localized_transfer` (0.5542 vs 0.2833); and (3) the remaining 23+ of 26 arms in `conformal_and_tail_risk_audit_summary`, including `combined_rich`, `probability_length_rich`, and `length_only`.

## EVIDENCE
- `combined_rich_fusion_summary`: `treatment`: `"combined_rich"`, `control`: `"probability_length_rich"`, `result`: `"null"`, `sampling_unit`: `"independent TEST300 question"`, `draws`: `10000`
- `auroc`: `point`: `0.004488888888888876`, `ci95`: `[-0.00853478707717048, 0.017111871638739506]`, `p_value`: `0.23407659234076592`, `holm_adjusted_p`: `1.0`, `holm_family_size`: `66`, `holm_reject`: `false`, `result`: `"null"`
- `brier`: `point`: `0.001046260216733319`, `ci95`: `[-0.002994558293482838, 0.005040813821001317]`, `p_value`: `0.2943705629437056`, `holm_adjusted_p`: `1.0`, `holm_family_size`: `66`, `holm_reject`: `false`, `result`: `"null"`
- `acceptance_contrast`: `control_accepted_count`: `0`, `treatment_accepted_count`: `0`, `paired_nonempty_risk_draws`: `0`, `accepted_risk_reduction`: `null`
- `bcea_three_way_summary`: `scope`: `"Frozen three-way requests. No new evidence was acquired. No post-acquisition benefit was measured."`, `target_certificate_claimed`: `false`, `evidence_acquired`: `false`, `evidence_benefit_measured`: `false`
- `gsmplus_localized_transfer`: `abstain` `error_rate`: `0.44583333333333336`, `escalate_evidence` `error_rate`: `0.7166666666666667`; `readme_localized_transfer`: `abstain` `error_rate`: `0.5541666666666667`, `escalate_evidence` `error_rate`: `0.2833333333333333`
- `conformal_and_tail_risk_audit_summary`: visible arms `acl_localized_transfer`, `acl_touckan_transfer`, and `cgm_prob_control` with `calibration_role`: `"CAL240"`, `sample_size`: `300`, `sampling_assumptions_established`: `false`, `target_certificate_claimed`: `false`, ending at `"accepted_error_ci95_nonempty_draws": "undefined_no_ac`

## RECOMMENDATION
KEEP

## experiment_10072_v848_ai2science_rust_parity.json

**SKIPPED_ALREADY_FLAGGED**

## experiment_10073_v848_sixteen_benchmark_regime_synthesis.evidence.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
The headline claim cannot be read from this excerpt because the artifact is truncated mid-JSON inside the `online` section before any synthesis summary, regime conclusions, or verdict token appears.

## WHAT WOULD REFUTE IT
Because the artifact lacks the headline claim, verdict token, 13 elided certification entries, and the truncated remainder of the 16-benchmark synthesis (all keys after the fourth entry of `grounded QA/fact/contradiction` in `online`), the exact falsifier depends on what the missing synthesis claims:
- If the missing headline claims universal or cross-regime superiority of energy/KAN methods (`adaptive_localized_energy`, `adaptive_kan_tsl_refit`) over the strongest baseline (`adaptive_probability_length_rich`), it is already refuted by the visible rows where `adaptive_probability_length_rich` beats them on `readme` (AUROC and Brier), beats `adaptive_localized_energy` on `qa` Brier (with AUROC CI spanning zero), and leads on the truncated fourth entry.
- If the missing headline claims calibrated/certified risk control from the `certification` panels, it would be refuted by the reuse of calibration data in temperature selection and lack of an independent test/target certificate, as well as zero accepted items across dialogue and strict alpha levels.
- If the missing headline claims a regime-specific or mixed synthesis (e.g., noting where energy features help vs. where `adaptive_probability_length_rich` dominates), it would be refuted if the remaining ~12 benchmarks or other regimes contradict the stated regime boundary, or if the reported contrasts omit `adaptive_probability_length_rich` as a comparator on other benchmarks.

## WAS THAT CHECKED
No. The excerpt lacks the top-level verdict, headline, and regime-synthesis sections (cut off mid-key at `"proba`), elides 13 of 16 `certification` benchmark entries, and omits all remaining `online` regimes and ~12 of 16 benchmarks. Within the visible portion, the `certification` panels explicitly disclaim certification and flag calibration reuse, and the visible `online` entries do include strong rival arms (`adaptive_probability_length_rich`, `adaptive_scale_bias`, frozen priors/prevalence) with 10,000-draw paired bootstrap CIs on independent `TEST300` units—showing mixed results where `adaptive_probability_length_rich` frequently ties or wins—but without the untruncated artifact and its actual claim/verdict token, it is impossible to verify whether the headline faithfully reflects those mixed results or overstates them.

## EVIDENCE
- Only two top-level keys appear before truncation: `"certification"` and `"online"`.
- Under `"certification"`: `"... 13 more entries elided ..."`.
- Visible `"certification"` panels state: `"affects_gate": false`, `"certification_claimed": false`, `"descriptive_only": true`, `"target_certificate_claimed": false`.
- Under `"crc_feasibility_phase_2606_29054"`: `"methodology": "HONEST_HEURISTIC: fixed-cut TEST diagnostics, no calibration or threshold selection; constant kappa=.5 betting illustration; not Kelly e-CRC reproduction"`.
- Under `"benchmark": "qa"`, `"scrc_test300_summary_2512_12844"`: `"scope": "Descriptive CAL150 comparisons: temperature selection reuses CAL; no independent TEST, joint-arm or source-to-target certificate. Single-cut CP is not grid-valid."`.
- Under `"online"` -> `"grounded QA/fact/contradiction"`, `"benchmark": "qa"`, contrast `"treatment": "adaptive_localized_energy"` vs `"control": "adaptive_probability_length_rich"`: AUROC `"lower": -0.002451463836798129`, `"upper": 0.01230096603524339`; Brier `"point": -0.010220934665470312`, `"lower": -0.018667119201069483`, `"upper": -0.002658156673444296`.
- Under `"benchmark": "fever"`, contrast `"treatment": "adaptive_localized_energy"` vs `"control": "adaptive_probability_length_rich"`: AUROC `"lower": -0.03031411642723711`, `"upper": 0.07524781089586206`; Brier `"point": 0.04211320379799696`, `"lower": 0.011921012897475618`, `"upper": 0.07272270005346765`; `"accepted_count": 7`, `"accepted_coverage": 0.023333333333333334`.
- Under `"benchmark": "readme"`, contrast `"treatment": "adaptive_localized_energy"` vs `"control": "adaptive_probability_length_rich"`: AUROC `"point": -0.049244444444444424`, Brier `"point": -0.04122977264545373`; contrast `"treatment": "adaptive_kan_tsl_refit"` vs `"control": "adaptive_probability_length_rich"`: AUROC `"point": -0.04626666666666668`, Brier `"point": -0.037622271737494134`.
- Artifact ends abruptly at `"proba` inside the fourth `"online"` entry.

## RECOMMENDATION
KEEP

## experiment_10073_v848_sixteen_benchmark_regime_synthesis.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
Across a sealed, aggregation-only synthesis of 16 authenticated benchmark audits, the primary method (`localized_contrastive_energy`) yields a complete null relative to the `probability_length_rich` baseline—failing to achieve positive pooled discrimination/calibration gains, failing alpha=0.1 risk certification, and establishing no causal padding-only or cross-benchmark length-regime coverage-drop claim.

## WHAT WOULD REFUTE IT
This `complete_null` headline would be refuted if the artifact's own rows showed any of the following: (1) a strictly positive primary pooled AUROC or Brier 95% confidence interval favoring `localized_contrastive_energy` over `probability_length_rich` across the 16 benchmarks (or across leave-one-benchmark-out subsets / length regimes), (2) valid `alpha=0.1` calibration certification (`calibration_certified: true` and `target_certificate_claimed: true`) where `localized_contrastive_energy` beats `probability_length_rich` on held-out `TEST300` accepted coverage without violating risk, or (3) a positive primary verdict asserted on the strength of the non-primary `combined_rich` fusion arm, an in-sample/oracle check, or a confounded cross-benchmark length-regime comparison. Note that the provided artifact excerpt elides 13 of 16 per-benchmark/LOO rows and truncates the JSON after `regimes["512"].alpha01_certification`, so any top-level keys alphabetically after `length_regime_and_4cell_causal_factorial_summary` (such as a full `k=16` primary pooled table) are not directly visible in this excerpt.

## WAS THAT CHECKED
Yes—refutation was genuinely possible, was tested against a serious baseline (`probability_length_rich`) using sealed upstream audits (`verifier_is_oracle = false`, no model load or label access), and did not occur for the primary claim. Specifically:
- Primary pooled performance (`leave_one_benchmark_out_summary`): all three visible `k=15` DerSimonian-Laird LOO estimates (omitting `general`, `dialogue`, and `qa`) are negative for both AUROC (`-0.0072` to `-0.0089`) and Brier (`-0.0024` to `-0.0026`) with 95% CIs spanning zero; although the full `k=16` pooled block and remaining 13 LOO entries are elided/truncated, three distinct leave-one-out subsets with small individual weights cannot all sit near `-0.008` (CI crossing zero) if the full `k=16` pooled effect were strictly positive.
- Length-regime discrimination and `alpha=0.1` FST-CP certification (`length_regime_and_4cell_causal_factorial_summary.regimes`): in the `1024` regime (`k=3`, `n=780`), `localized_contrastive_energy` significantly loses on pooled AUROC (`-0.0282`, 95% CI `[-0.0499, -0.0065]`) and certifies on 0/780 items vs 111/780 (`0.1423`) for `probability_length_rich`; in the `512` regime (`available_k=10`, `n=2900`), `localized_contrastive_energy` again trails `probability_length_rich` on accepted coverage (`84/2900` vs `119/2900`). The fact that `probability_length_rich` *does* certify at `alpha=0.1` on `wiki` and both arms certify at `alpha=0.2` on `acl` and `wiki` shows the certification machinery could produce non-zero passes and did not silently default empty counts to zero error (`accepted_error` is explicitly `"undefined_no_accepted_items"`).
- Secondary fusion arm (`combined_rich_fusion_meta_summary`): the DerSimonian-Laird pooling machinery *does* detect a positive pooled AUROC (`+0.0132`, CI `[+0.0034, +0.0231]`) and Brier (`+0.0068`, CI `[+0.0022, +0.0113]`) across `available_k=14` (`missing_benchmarks: ["general", "dialogue"]`), proving the pooling pipeline can return positive results; the artifact explicitly flags this contrast `"fair_primary": false` and does not promote it to a positive headline verdict.
- Conformal certification, causal factorial, and cost controls: `conformal_scrc_ctrc_bbcrc_ecrc_bcea_certification_summary` explicitly sets `target_certificate_claimed: false` and `sampling_assumptions_established: false`; the cross-benchmark length comparison explicitly sets `causal_padding_effect_identified: false` and `prediction_set_coverage_drop_identified: false`; the 2x2 factorial (`C0`–`C3`) isolates zero shift for chunked-1024 (`C2` vs `C0`) and a `15.8917` logit shift only in the `C3` interaction cell, scoped strictly as `"TBIK/BlockLock motivation only... No replication claim"`; and `native_codeagent_cost` sets `local_speedup_claim: false`.
- Gate checks vs missing/truncated items: owned milestone checks (`ast_importer_check`, `owned_pytest`, `ruff_check`) passed, while `health_run.repository_health` timed out (`affects_gate: false`). As noted above, the full `k=16` primary pooled block and remaining elided per-benchmark rows are absent from the truncated excerpt.

## EVIDENCE
- `"honest_verdict": "complete_null_v848_sixteen_benchmark_regime_synthesis"`
- `"aggregation_only": true`, `"benchmark_count": 16`, `"evaluator_vault_opened": false`, `"label_access_count": 0`, `"inference_substrate": "no_model_load_v848_sealed_aggregate_synthesis"`
- In `"leave_one_benchmark_out_summary"`: `"omitted": "general"` has AUROC `"point": -0.007152040540147602` with `"ci95"` `[-0.020717566487302323, 0.006413485407007119]`; `"omitted": "dialogue"` has AUROC `"point": -0.008917076893573364` with `"ci95"` `[-0.023173720660181023, 0.005339566873034293]`; `"omitted": "qa"` has AUROC `"point": -0.007458406937583304` with `"ci95"` `[-0.024845899047491436, 0.009929085172324829]`
- In `"length_regime_and_4cell_causal_factorial_summary"` -> `"regimes"` -> `"1024"` -> `"pooled"`: AUROC `"point": -0.028177335534302246` with `"ci95"` `[-0.04988582046022803, -0.0064688506083764655]`; Brier `"point": -0.015899255957907987`
- In `"regimes"` -> `"1024"` -> `"acceptance"`: `"localized_contrastive_energy"` has `"accepted_count": 0`, `"accepted_coverage": 0.0`, `"applicable_n": 780`; `"probability_length_rich"` has `"accepted_count": 111`, `"accepted_coverage": 0.1423076923076923`
- In `"regimes"` -> `"512"` -> `"acceptance"`: `"localized_contrastive_energy"` has `"accepted_count": 84`, `"accepted_coverage": 0.028965517241379312`, `"applicable_n": 2900`; `"probability_length_rich"` has `"accepted_count": 119`, `"accepted_coverage": 0.04103448275862069`
- `"accepted_error": "undefined_no_accepted_items"`, `"certification_score_basis": "CAL240 only; TEST errors cannot change calibration certification"`, `"target_certificate_claimed": false`, `"sampling_assumptions_established": false`
- In `"combined_rich_fusion_meta_summary"`: `"available_k": 14`, `"fair_primary": false`, `"point": 0.013239064821765734`
- `"causal_padding_effect_identified": false`, `"padding_only_effect_identified": false`, `"prediction_set_coverage_drop_identified": false`, `"local_speedup_claim": false`
- In `"zero_shift_chunked_1024_summary"`: `"max_abs_logit_diff": 0.0`; in `"factorial_interaction"`: `"max_abs_logit_diff": 15.89171701669693`; `"interpretation": "TBIK/BlockLock motivation only. Chunked-1024 C2 equals C0 in this frozen runtime. No replication claim."`

## RECOMMENDATION
KEEP

## experiment_10074_v848_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is an administrative reconciliation and receipt artifact (`no_model_load_v848_capstone`) that runs no model, measures no new science, and makes no comparative scientific claim; its top-level verdict is `blocked_v848_upstream_reconciliation`. What would falsify the receipt's administrative integrity would be: (1) emitting a positive scientific or unblocked verdict despite a disqualified/missing upstream producer (`source_experiment: 10072`), (2) flipping any upstream null (`10063`, `10070`, `10071`) into a positive claim or setting `scientific_success_inferred` to `true`, (3) reporting `paper_ready: true` while any of the G1-G4 publication gates failed, or (4) discrepancies inside the 11 elided `outcome_rows`, 7 elided `gate_check_summary` entries, or the truncated tail of the artifact.

## WAS THAT CHECKED
Yes, for the receipt checks present in this excerpt: the artifact explicitly blocks the top-level verdict (`blocked_v848_upstream_reconciliation`) when `ai2science_rust_parity_summary` (`source_experiment: 10072`) is `disqualified` with `measured_outcome_available: false`; preserves upstream nulls (`10063`, `10070`, `10071`) with `scientific_success_inferred: false` and `current_measurement: false` across summaries; runs owned checks (`owned_tests`, `ast_importer_check`, `ruff`, `owned_statement_coverage`) and `scripts/publication_gate.py --json` (G1-G4 passing with `unmet_gates: []`); and records `health_run` timeouts (`historical_e2e`, `repository_health`) with `affects_gate: false`. No scientific hypothesis or rival baseline comparison was run because the artifact performs no measurement. The 11 elided `outcome_rows`, 7 elided `gate_check_summary` entries, and truncated end of `shifted_learning_summary` are not inspectable in this excerpt.

## EVIDENCE
- `"honest_verdict": "blocked_v848_upstream_reconciliation"`
- `"claim_scope": "Administrative reconciliation only; no scientific success inferred."`
- `"methodology": "Authenticate all fourteen outcomes. Measure no new science. Owned checks determine readiness. Missing outcomes stay unknown. External blocks stay blocked."`
- `"inference_substrate": "no_model_load_v848_capstone"`
- `"MODEL_SPECS": []`
- `"current_measurement": false`
- `"scientific_success_inferred": false`
- `"ai2science_rust_parity_summary"` with `"source_experiment": 10072`, `"disposition": "disqualified"`, `"measured_outcome_available": false`, and `"target_model": "unknown_missing_producer"`
- `"ai2science_science_summary"` and `"shifted_learning_summary"` with `"disposition": "null"`
- `"reconciliation_ready_score": 1`, `"paper_ready": true`, `"unmet_gates": []`, and `"Require stable G1-G4 and independent replication. Administrative readiness does not establish scientific efficacy."`

## RECOMMENDATION
KEEP
