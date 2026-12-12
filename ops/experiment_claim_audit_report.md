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
| NO_CLAIM | 3 |
| CANNOT_DETERMINE | 2 |

## experiment_10136_v853_mmlu_shifted_self_learning.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a prospective prediction-sealing and readiness receipt artifact (`verdict_class` is `"null"`, and `TEST300` efficacy is explicitly left unmeasured), so there is no comparative efficacy claim to falsify; the `STREAM360` arm metrics are reported descriptively without claiming that online adaptation or KAN-CL beats the frozen baseline (indeed, the cheapest serious baseline, `frozen_from_mmlupro`, has better Brier and logloss on `STREAM360` than every online adaptation arm). What would refute the artifact's operational receipt assertions would be evidence that the sealed `TEST300` vault was opened or its labels accessed, that online heads fit on future blocks before sealing predictions, that shadow proxies perturbed predictions or updates, or that crash-recovery replay diverged from a full run. Any future comparative efficacy claim would require opening `TEST300` (which this artifact intentionally lacks) and demonstrating gains over the frozen `mmlupro` prior and matched online controls (`spline_refit_*`, `probability_*`).

## WAS THAT CHECKED
Yes for the operational receipt invariants, and not applicable (by design, deferred) for `TEST300` efficacy. Specifically:
- Vault and label isolation were tracked in top-level counters (`evaluator_vault_opened`, `evaluator_vault_unopened`, `test_label_access_count`, `calibration_label_access_count`, `training_label_access_count`) and confirm zero `TEST300` label access.
- Pre-feedback ordering is checked via block-0 identity between `frozen_from_mmlupro` and `spline_refit_from_mmlupro` in `rows` and strictly past `fit_blocks` (`[]`, `[0]`, `[0, 1]`) across shadow traces.
- Crash-recovery determinism and shadow non-interference were checked in `recovery_evidence`, `crash_recovery_receipts`, and `shadow_non_interference_max_abs_diff`, all showing `0.0` max absolute diff and `checkpoint_bytes_identical: true`.
- Owned unit tests, coverage, and linting passed in `gate_check_summary` (the separate repo-wide `health_run` timed out on `repository_health`, explicitly flagged `affects_gate: false`).
- Held-out `TEST300` efficacy and full 96-row / 2,880-row per-block/per-unit audits beyond the unelided entries are not checked here because `TEST300` remains sealed and most row entries are elided in the artifact view.

## EVIDENCE
- `honest_verdict`: `"null_prospective_online_predictions_sealed_test300_unopened"`
- `verdict_class`: `"null"`
- `methodology`: `"Fit residual heads from released TRAIN360 only. Compare both frozen priors and matched online controls. KAN-CL anchors spline knots using Fisher and activation importance. Prediction seals precede feedback. TEST300 efficacy stays unmeasured."`
- `mmlu_online_predictions_ready_score`: `1`
- `evaluator_vault_opened`: `false`, `evaluator_vault_unopened`: `true`, `test_label_access_count`: `0`, `calibration_label_access_count`: `0`, `training_label_access_count`: `360`
- `verifier_is_oracle`: `false`, `inference_substrate`: `"deterministic_cpu_cached_logit_spline_adaptation"`, `inference_substrate_class`: `"no_model_load"`
- `shadow_limitations`: `"Paper-inspired proxies only. No formal risk, FDR, or deployment guarantee applies."`, `formal_guarantee_claimed`: `false`, `non_interfering`: `true`, `affects_predictions`: `false`, `affects_updates`: `false`, `shadow_non_interference_max_abs_diff`: `0.0`
- `recovery_evidence`: `passed`: `true`, `checkpoint_bytes_identical`: `true`, `max_abs_diff`: `0.0`, `e2e_020_recovery_max_abs_diff`: `0.0`
- `prior_comparison_summary`: `"frozen_from_mmlupro"` (`brier`: `0.24942331651548502`, `logloss`: `0.6919874617860816`, `n`: `360`) vs `"probability_from_mmlupro"` (`brier`: `0.25877075275534506`, `logloss`: `0.7800085928052023`), `"spline_refit_from_mmlupro"` (`brier`: `0.27385692153469465`, `logloss`: `1.0051622198220878`), `"kan_cl_from_mmlupro"` (`brier`: `0.27400762401242906`, `logloss`: `1.0056625550279397`)
- `online_seal_reference`, `sealed_online_predictions_reference`
- `health_run`: `affects_gate`: `false`, `timeouts`: `"repository_health"`

## RECOMMENDATION
KEEP

## experiment_10137_v853_mmlu_decision_audit.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
In a one-shot sealed MMLU TEST300 audit, `localized_contrastive_energy` fails to beat the `probability_length_rich` control on the pre-registered primary joint AUROC and Brier gate (and no secondary test or conformal certificate rescues it), yielding an honest null verdict.

## WHAT WOULD REFUTE IT
This null verdict would be refuted either by (1) the primary contrast (`localized_contrastive_energy` vs `probability_length_rich`) showing positive 95% paired-bootstrap confidence intervals (lower bound > 0) with Holm-Bonferroni rejection on both AUROC and Brier, or (2) evidence that the null was an artifact of an untestable design—such as degenerate labels, zero headroom above the baseline, leaked/refit splits distorting the comparison, or missing/invalid row fields read as zero. Note that for selective acceptance specifically, the artifact lacks any nonempty acceptance draws in either primary arm (`control_accepted_count` = 0, `treatment_accepted_count` = 0), so conditional accepted-risk reduction could not be evaluated; however, continuous discrimination (AUROC) and calibration (Brier) had substantial headroom and gave the treatment a genuine chance to win.

## WAS THAT CHECKED
Yes. In `primary_gap_oracle_distinct_summary`, `localized_contrastive_energy` was tested against a serious baseline (`probability_length_rich`) on 300 sealed, balanced MMLU test items (`error_count` = 150 out of `sample_size` = 300 across the four strata, with baseline AUROC 0.613–0.683 leaving ample headroom) using 10,000 paired question bootstrap draws and Holm-Bonferroni correction across 94 tests, with labels opened only after seal authentication and an independent ground-truth oracle (`verifier_is_oracle = false`). Rather than clearing the superiority gate, the treatment trailed the control in point estimates overall (AUROC `-0.0252`, Brier `-0.0036`) and across all four `macro_discipline_stratification_summary` strata (`Humanities`, `Other`, `STEM`, `Social Sciences`), with every 95% CI crossing zero and `holm_reject: false`. The fusion arm (`combined_rich_fusion_summary`), secondary contrast (`secondary_cgm_summary`), and alternative energy baselines (`legacy_raw_energy`, `fes_free_energy_proxy`, `hallufield_thermo_energy`) likewise failed to beat their controls, and all four conformal summaries set `target_certificate_claimed: false`. The artifact excerpt omits 297 of 300 `rows`/`per_unit_rows`, 37 of 40 `paired_bootstrap_contrasts`, and the tail of `shifted_self_learning_audit_summary`, and the non-gating full-repo `repository_health` pytest timed out, but none of those can overturn the failed primary gate under the stated `primary_gate` rule (and `row_lint` and `verifier_check` both passed).

## EVIDENCE
- `"honest_verdict": "null"`
- `"methodology": "One sealed TEST300 audit. No fits or threshold changes follow opening. Draw 10000 paired question samples with seed 10118. Artifact seed is 10137. Only the primary joint interval gate supports positive. Holm-adjusted secondary tests cannot rescue primary. All certificates remain calibration diagnostics."`
- `"primary_gate": "Require positive primary 95% intervals and Holm rejection. Secondary tests cannot rescue primary."`
- `"seals_authenticated_before_label_open": true`, `"authentication_monotonic_timestamp_ns": 2378485761546613`, `"label_open_monotonic_timestamp_ns": 2378485766349095`
- `"primary_gap_oracle_distinct_summary"`: `"control": "probability_length_rich"`, `"treatment": "localized_contrastive_energy"`, `"result": "null"`
- Primary AUROC contrast: `"point": -0.025155555555555487`, `"lower": -0.05522320039126755`, `"upper": 0.005028347875593104`, `"p_value": 0.9483051694830517`, `"holm_adjusted_p": 1.0`, `"holm_family_size": 94`, `"holm_reject": false`
- Primary Brier contrast: `"point": -0.0035883844060802528`, `"lower": -0.007414774121213779`, `"upper": 0.00015850521107084147`, `"p_value": 0.9662033796620338`, `"holm_reject": false`
- Primary acceptance contrast: `"control_accepted_count": 0`, `"treatment_accepted_count": 0`, `"paired_nonempty_risk_draws": 0`, `"accepted_risk_reduction": null`
- Balanced corpus and non-ceiling baseline headroom: `"sample_size": 300`, `"error_count": 150`; in `"macro_discipline_stratification_summary"`, `"probability_length_rich"` vs `"localized_contrastive_energy"` AUROC is `"auroc": 0.6405460060667341` vs `"auroc": 0.6243680485338726` (Humanities), `"auroc": 0.6390977443609023` vs `"auroc": 0.6` (Other), `"auroc": 0.6127450980392157` vs `"auroc": 0.5743464052287581` (STEM), `"auroc": 0.6831168831168831` vs `"auroc": 0.6562770562770562` (Social Sciences)
- Fusion and secondary contrasts also null: `"combined_rich_fusion_summary"` (`"point": -0.019022222222222163`, `"point": -0.001998512930519225`, `"result": "null"`), `"secondary_cgm_summary"` (`"point": 0.034222222222222154`, `"p_value": 0.12088791120887911`, `"holm_reject": false`, `"result": "null"`)
- No certificates claimed: `"target_certificate_claimed": false` (across `bcea_three_way_summary`, `conformal_and_tail_risk_audit_summary`, `cpr_conformal_summary`, `geoca_conformal_summary`)
- Artifact checks: `"flag_count": 0`, `"name": "row_lint"`, `"passed": true`

## RECOMMENDATION
KEEP

## experiment_10138_v853_mmlu_c2_complete_cost.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
Experiment 10138 completes a live GPU1 complete-cost inventory for Zero-Shift C2 on the first 100 `cais/mmlu` `TRAIN360` items across three fresh processes while preserving exact cross-process determinism, 30-head parity with Exp10135, exact non-interfering CPU adaptation replay, and closed source labels, without making any accuracy, generalization, or speedup claim.

## WHAT WOULD REFUTE IT
Any of the following observations in the artifact's own data would refute the headline claim:
1. Non-zero cross-process numerical or matrix drift across the three fresh GPU1 processes (non-zero cross-process logit error, probability diff, or drift) or unequal tensors between uncached and reused preparation arms.
2. Failure to match the 30 frozen Exp10135 heads (decision parity rate below 1.0, failed preflight parity, or material probability divergence).
3. Broken adaptation replay or label leakage (non-exact readback, interference, opened evaluator vault, or non-zero label access count).
4. Incomplete or failed live GPU1 forward execution (fewer than 600 completed forwards, failed forward calls, or execution blocker) or failed owned milestone gates.
5. Inconsistent cost accounting where component service latencies fail to reconcile with the reported complete service mean or Amdahl ceilings.

Note that the artifact lacks any gating latency threshold (all timing, Amdahl, amortization, and prep-reuse comparisons are explicitly descriptive and non-gating), lacks a C2-vs-C3 cost comparison (empty list), and lacks held-out evaluation or speedup claims; none of those are asserted by the headline.

## WAS THAT CHECKED
Yes, across live execution receipts and verification gates in the artifact:
1. Cross-process Zero-Shift C2 determinism was checked across three fresh GPU1 processes (`process_0`, `process_1`, `process_2`, 200 completed forwards each, 600 total) via SHA256 equality of complete float32 matrices and probability comparisons; all drift and logit-error metrics are `0.0`, and reused-vs-uncached preparation tensors matched with `0.0` max absolute diff.
2. Parity with all 30 frozen Exp10135 heads was checked both in `real_heads_preflight` and across the live run; decision parity is `1.0` and max absolute head probability diff is `2.3869795029440866e-15`.
3. Adaptation replay of released Exp10136 `TRAIN360` state (12 blocks, 360 items) was checked for exact readback, noninterference, and zero label/evaluator-vault access; all passed.
4. Service and adaptation cost components reconcile arithmetically with the reported complete service mean (`2.5179577921299883` s/item, plus `0.804277081` s / 360 items = `2.520191895132766` s/item in the Amdahl summary), and the Amdahl summary explicitly shows non-LLM acceleration is capped at `1.076953191026483`x while `local_speedup_claim` is `false` everywhere. (In `per_unit_rows`, the `reused` arm `process_1` is slightly slower overall at `2.5215` s than the `uncached` arms at `2.5150` s and `2.5174` s, which is consistent with the artifact's explicit disclaimer of any steady-state speed claim.)
5. Owned milestone gates (`ast_importers`, `owned_pytest`, `coverage_combine`, `100.0%` owned statement coverage) passed. The separate full-repository `health_run` (`repository_health`) timed out at `300.084` s (`exit_code: -9`, `passed: false`), which is explicitly recorded as non-gating under `gate_policy: "current_milestone_only_v1"`. No C3 comparator was checked (`c2_vs_c3_cost_comparison` is empty), and no held-out generalization or oracle-verifier value claim was made (`verifier_is_oracle` is `false`, `role` is `TRAIN360`, labels remain closed).

## EVIDENCE
- `honest_verdict`: `"complete_positive_v853_mmlu_c2_complete_cost"`, `verdict_class`: `"positive"`, `mmlu_c2_complete_cost_ready_score`: `1`, `c2_complete_cost_ready_score`: `1`, `service_cost_ready_score`: `1`, `adaptation_cost_ready_score`: `1`, `cost_inventory_ready_score`: `1`
- `methodology`: `"First 100 public cais/mmlu TRAIN360 items. Three fresh GPU1 processes retain Zero-Shift C2. Two memory-cleared forwards score each supplied answer. All 30 frozen Exp10135 heads are checked. Released Exp10136 state supplies CPU adaptation. Source labels and evaluator files stay closed. Costs and cross-family comparisons are descriptive. External leads give no local hardware speed evidence."`
- `total_live_forwards`: `600`, `planned_forwards`: `600`, `forward_calls_completed`: `200`, `forward_calls_failed`: `0`, `execution_blocker`: `null`, `verifier_is_oracle`: `false`
- `cross_process_max_abs_drift`: `0.0`, `max_cross_process_prob_diff`: `0.0`, `spot_check_max_abs_logit_error` (`conditional`: `0.0`, `unconditional`: `0.0`), `all_prep_tensors_equal`: `true`, `shared_prep_ab_max_abs_diff`: `0.0`
- `native_decision_parity_rate`: `1.0`, `max_abs_head_prob_diff`: `2.3869795029440866e-15`, `real_heads_preflight_parity_passed`: `true`, `head_count`: `30`
- `noninterference`: `true`, `readback_exact`: `true`, `evaluator_vault_opened`: `false`, `label_access_count`: `0`
- `complete_service_mean_s`: `2.5179577921299883`, `complete_clock_s`: `0.804277081`, `amdahl_ceiling`: `13.994912708114425`, `amdahl_ceiling`: `1.076953191026483`
- `local_speedup_claim`: `false`, `timing_affects_gate`: `false`, `affects_gate`: `false`, `c2_vs_c3_cost_comparison`: `[]`
- `gate_policy`: `"current_milestone_only_v1"`, `owned_pytest` (`passed`: `true`, `exit_code`: `0`), `percent_covered`: `100.0`
- `health_run`: `repository_health` (`passed`: `false`, `timed_out`: `true`, `exit_code`: `-9`, `affects_gate`: `false`)

## RECOMMENDATION
KEEP

## experiment_10139_v853_mmlu_rust_parity.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
An independent safe-Rust float64 binary (`contrastive_energy_10139`) reproduces the Python implementation's scores and exact decisions across all 900 MMLU items and 30 frozen heads with zero unsafe blocks or panic operations, while making no efficacy, speedup, or formal-proof claim.

## WHAT WOULD REFUTE IT
Any numerical divergence between the Rust binary and the Python reference beyond float64 rounding tolerance across the 900 items, 30 heads, or 14 scored/conformal outputs; any decision disagreement (`decision_agreement_exact` false or `decision_agreement_rate` < 1.0); a build, test, or native execution failure (`exit_code` != 0); any `unsafe` block or panic operation in the native binary; or evidence that Rust echoed Python's output rather than computing independently (e.g., identical output hashes or uniformly zero diffs where independent float64 arithmetic should show rounding residuals). Note that the artifact does not inline the numeric parity tolerance threshold or the positive/negative decision class counts (to inspect decision balance directly), though continuous float64 parity across 14 outputs is independently falsifiable and mechanical pre-pass checks flagged no degeneracy.

## WAS THAT CHECKED
Yes. Independent execution and comparison were checked across all 900 items (`per_unit_rows`, `item_count`) and 30 heads (`rows`, `head_count`) by running the compiled release binary (`native_receipt`) against `operands.json` and comparing `native.json` against `python.json` (`prediction_references`, `parity_summary`, `max_abs_parity_diff_overall`, `decision_agreement_exact`, `decision_agreement_rate`). Independent float64 execution is corroborated by distinct output SHA-256 digests and realistic `1e-16` to `5.68e-14` floating-point residuals across 11 of 14 output families. Build, unit tests, and safety/coverage checks were checked in `gate_check_summary`, `kani_discipline_summary`, and `owned_statement_coverage`. The artifact explicitly scopes out efficacy, speedup (where native process time is slower than Python batch time), and formal Kani proof. Separately, the non-gating `health_run` failed (`package_clippy` failed on `carnot-core` lib with an unneeded-late-initialization lint; `historical_e2e` and `repository_health` timed out), which does not refute parity of the milestone binary under `current_milestone_only_v1`.

## EVIDENCE
- `honest_verdict`: `"complete_positive_v853_mmlu_rust_parity"`, `verdict_class`: `"positive"`, `mmlu_rust_parity_ready_score`: `1`
- `methodology`: `"All 900 MMLU items and 30 frozen heads use independent native float64 scoring. Public CAL factors supply binary operands. No label files, fitting, or model loads occur. Parity gives no efficacy or speed claim. Kani discipline does not mean formal proof."`
- `item_count`: `900`, `head_count`: `30`, `decision_agreement_exact`: `true`, `decision_agreement_rate`: `1.0`, `max_abs_parity_diff_overall`: `5.684341886080802e-14`
- `parity_summary` non-zero float64 residuals: `prob_all_heads_diff`: `5.684341886080802e-14`, `sc_conformal_diff`: `5.684341886080802e-14`, `ecrc_slice_diff`: `4.263256414560601e-14`, `caelum_diff`: `7.327471962526033e-15`, `bbcrc_bcea_diff`: `3.885780586188048e-16`
- Distinct `prediction_references` digests: `python` `"sha256:6e69b05d697f9ccb6fab28b573375deda37cfdd41e2f88277339006715501ce7"` vs `rust` `"sha256:eea43fe51884418c6c78a30a2229650a6c6d463d9748d2b3814d14fb369c2bb1"`
- `native_receipt`: `name` `"native_score"`, `exit_code` `0`, `passed` `true`; `gate_check_summary`: `cargo_build` (`exit_code` `0`, `passed` `true`), `cargo_test` (`exit_code` `0`, `passed` `true`)
- `kani_discipline_summary`: `unsafe_blocks` `0`, `panic_operations` `0`, `checked_bounds` `true`, `finite_guards` `true`, `formal_kani_proof` `false`; `unsafe_block_count` `0`
- `descriptive_speedup_summary`: `native_process_s` `1.5171830859035254`, `python_batch_s` `0.8760302239097655`, `timing_is_gate` `false`; `timing_scope`: `"CPU replay; native time includes startup and IO; descriptive only"`
- `gate_policy`: `"current_milestone_only_v1"`; `health_run`: `affects_gate` `false`, `failed`: `"package_clippy"`, `"historical_e2e"`, `"repository_health"`

## RECOMMENDATION
KEEP

## experiment_10140_v853_twenty_benchmark_regime_synthesis.evidence.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
No headline claim or verdict is visible in this truncated excerpt of the twenty-benchmark regime synthesis artifact, because the JSON cuts off mid-object inside `"online"` before any summary, pooled-synthesis, or verdict section appears.

## WHAT WOULD REFUTE IT
Because the headline claim and verdict token are absent from the truncated excerpt, what would refute the claim depends on what the unseen synthesis section actually asserts:
- If the unseen headline claims a positive pooled benefit of `adaptive_localized_energy` (or an energy method) over the strongest adaptive rival (`adaptive_probability_length_rich`), refutation would be a pooled meta-analytic 95% CI straddling zero or negative, or losses against `adaptive_probability_length_rich` on individual benchmarks.
- If the unseen headline claims an honest null or regime-dependent heterogeneity across the 20 benchmarks, refutation would be a missing serious rival, an unexcluded invalid-row subset, or inconsistent pooling across the elided 17 benchmarks and unseen regime blocks.
- If the unseen headline claims conformal/risk-control certification, refutation would be zero accepted items, uncertified calibration, or reuse of calibration data in temperature/threshold selection (already disclaimed on the visible certification panels).

The artifact excerpt lacks the headline claim, verdict token, overall pooled meta-analysis metadata (including which treatment/control pair is pooled in `"leave_one_out"`), 14 of 17+ `"certification"` entries, 17 of 20 `"leave_one_out"` entries, the remainder of `"online"` (other benchmarks and regimes), and all top-level keys sorted alphabetically after `"online"`.

## WAS THAT CHECKED
No — the headline claim cannot be checked against the data because the artifact text is truncated mid-object right after `"direction": "positive favors treatment",` inside the `"readme"` benchmark under `"online"`.

Within the visible data only, refutation WAS genuinely possible and did occur against a serious rival (`adaptive_probability_length_rich`):
- In `"leave_one_out"` (3 of 20 entries visible), the pooled AUROC and Brier point estimates are slightly negative with 95% CIs straddling zero and high heterogeneity (`I2` ~62–77%), though the contrast pair being pooled is not named in the visible block.
- In `"online"` under `"grounded QA/fact/contradiction"`, `adaptive_localized_energy` vs. `adaptive_probability_length_rich` ties on AUROC and loses on Brier on `"qa"`, ties on AUROC and wins on Brier on `"fever"`, and loses on both AUROC and Brier on `"readme"`.
- In `"certification"`, all visible panels explicitly disclaim certification (`"certification_claimed": false`, `"target_certificate_claimed": false`, `"affects_gate": false`, `"descriptive_only": true`) and disclose CAL reuse on `"qa"`.

Without the untruncated verdict/summary fields and the remaining benchmarks/regimes, it cannot be determined whether those visible mixed/null results support an honest-null/regime-heterogeneity claim or refute/overstate a positive claim.

## EVIDENCE
- Top-level keys present in the excerpt: `"certification"`, `"leave_one_out"`, `"online"`.
- Elision markers present: `"... 14 more entries elided ..."` under `"certification"`, and `"... 17 more entries elided ..."` under `"leave_one_out"`.
- Explicit non-claim flags in `"certification"`: `"affects_gate": false`, `"certification_claimed": false`, `"descriptive_only": true`, `"target_certificate_claimed": false`, `"scope": "Descriptive CAL150 comparisons: temperature selection reuses CAL; no independent TEST, joint-arm or source-to-target certificate. Single-cut CP is not grid-valid."`, `"methodology": "HONEST_HEURISTIC: fixed-cut TEST diagnostics, no calibration or threshold selection; constant kappa=.5 betting illustration; not Kelly e-CRC reproduction"`.
- `"leave_one_out"` (`"omitted": "general"`, `"k": 19`, `"method": "DerSimonian-Laird"`): `"auroc"` has `"point": -0.009203678423604068`, `"I2": 67.1757102383153`, `ci95` endpoints `-0.02057894994870487` and `0.002171593101496736`; `"brier"` has `"point": -0.0027375848948741587`, `ci95` endpoints `-0.007886001729648531` and `0.0024108319399002136`.
- `"online"` contrasts for `"treatment": "adaptive_localized_energy"` vs. `"control": "adaptive_probability_length_rich"`:
  - `"benchmark": "qa"`: `"auroc"` `"point": 0.003466666666666729` (`"lower": -0.002451463836798129`, `"upper": 0.01230096603524339`); `"brier"` `"point": -0.010220934665470312` (`"lower": -0.018667119201069483`, `"upper": -0.002658156673444296`).
  - `"benchmark": "fever"`: `"auroc"` `"point": 0.022088888888888936` (`"lower": -0.03031411642723711`, `"upper": 0.07524781089586206`); `"brier"` `"point": 0.04211320379799696` (`"lower": 0.011921012897475618`, `"upper": 0.07272270005346765`).
  - `"benchmark": "readme"`: `"auroc"` `"point": -0.049244444444444424` (`"lower": -0.07716071334492389`, `"upper": -0.02417877913882467`); `"brier"` `"point": -0.04122977264545373` (`"lower": -0.05971972905879919`, `"upper": -0.023500149023635307`).
- Final lines of the artifact text: `"control": "adaptive_probability_length_rich",` followed by `"direction": "positive favors treatment",`.

## RECOMMENDATION
KEEP

## experiment_10140_v853_twenty_benchmark_regime_synthesis.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
The 20-benchmark sealed aggregate regime synthesis yields a complete null verdict (`complete_null_v853_twenty_benchmark_regime_synthesis`) with no primary method gain, no local runtime speedup claim, and no C2-over-C3 accuracy ordering established.

## WHAT WOULD REFUTE IT
The null synthesis verdict would be refuted if, in the artifact's own 20-benchmark primary evaluation or regime-stratified synthesis, the primary arm (`localized_contrastive_energy`) beat the real rival comparator (`probability_length_rich`) under the prespecified fair primary gate (positive pooled or regime-level AUROC/Brier or certified selective acceptance gain), or if the two positive pooled meta-analyses visible in the excerpt (`cgm_meta_summary` over `k=9` and `combined_rich_meta_summary` over `k=18`) were actually valid primary contrasts rather than non-primary/incomplete exploratory analyses, or if disqualified/invalid benchmark rows were miscounted or read from wrong keys to produce an artificial null. The excerpt lacks the entire primary 20-benchmark synthesis, regime-level tables, prespecified gate criteria, `honest_verdict` rationale, 17 of 20 entries in `authenticated_audit_references`, 17 of 20 cells in `cgm_meta_summary` and `combined_rich_meta_summary`, and all top-level keys alphabetically after `cross_runtime_c0_c2_c3_summary` because the JSON is truncated mid-object at `prior_v848_padding_groups.regimes.1024.pooled`.

## WAS THAT CHECKED
Partially no. The artifact is truncated before the primary synthesis, regime breakdown, gate definitions, and verdict block, so refutation of the `complete_null` headline cannot be audited end to end:
1. Could it have failed: Unverifiable for the main 20-benchmark claim because the primary arm (`localized_contrastive_energy`) pooled and per-regime synthesis tables and gate thresholds are truncated away. In the two meta-analyses that are visible, pooled AUROC and Brier 95% CIs are strictly positive (`cgm_meta_summary` at `k=9` and `combined_rich_meta_summary` at `k=18`), but `combined_rich_meta_summary` is marked `fair_primary: false` on `qa`, `cgm_meta_summary`'s treatment/control definition is elided (its 3 visible cells are `null`), and the truncated section is needed to confirm whether both are excluded from the primary gate.
2. Who is the oracle: Checked in pre-pass (`verifier_is_oracle = false`).
3. What did the model see: Checked as a sealed aggregation (`aggregation_only: true`, `MODEL_SPECS: []`); visible `alpha01_certification` rows state calibration is sealed on `CAL240` without test-set feedback, though the other 17 benchmark audits are elided.
4. What would a real rival do: Checked in the visible `L_pad=1024` `alpha01_certification` slice (`acl`, `wiki`, `codeagent`), where the real baseline `probability_length_rich` beats or ties `localized_contrastive_energy`, and in the visible C0/C1/C2/C3 factorial and CPU fp32 summaries, where all secondary claims are explicitly hedged (`local_speedup_claimed: false`, `c2_more_accurate_than_c3_claimed: false`, `causal_padding_effect_identified: false`). The rival comparison across the full 20 benchmarks and across `L_pad=512` is truncated out.
5. Which rows count: Partially checked. Disqualification of `experiment_id: 10107` is explicitly preserved in `c2_vs_c3_cost_integration_summary`, but validity flags and row-level fields for the 17 elided audit references and the truncated primary synthesis rows cannot be inspected.

## EVIDENCE
- `"aggregation_only": true`, `"benchmark_count": 20`, `"... 17 more entries elided ..."`
- `"cgm_meta_summary"`: `"available_k": 9`, `"point": 0.04128082138101767`, `0.01950130804801877`, `0.06306033471401656`
- `"combined_rich_meta_summary"`: `"available_k": 18`, `"control": "probability_length_rich"`, `"treatment": "combined_rich"`, `"fair_primary": false`, `"point": 0.01018708342767949`, `0.0017603131160103154`, `0.018613853739348665`
- `"primary_arm": "localized_contrastive_energy"`, `"accepted_coverage": 0.0`, `"accepted_coverage": 0.37`
- `"source_verdict": "disqualified"`, `"scope": "Costs use different corpora. Exp10107 retains its source disqualification."`
- `"local_speedup_claimed": false`, `"c2_more_accurate_than_c3_claimed": false`, `"causal_padding_effect_identified": false`, `"domain_runtime_confounded": true`, `"interpretation": "C2 equals C0 on matched short inputs. C2 and C3 both differ from CPU fp32. No accuracy ordering is established."`
- `"prior_v848_padding_groups"`, `"pooled": {`

## RECOMMENDATION
KEEP

## experiment_10141_v853_musr_cohort_authority.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a cohort-synthesis and sealing receipt artifact making no comparative or scientific efficacy claim, so there is no scientific hypothesis to refute. Its operational readiness receipt (`musr_cohort_authority_ready_score: 1`) would be falsified if the 300-item MuSR cohort failed prior-roster overlap or narrative deduplication checks, failed class balancing across roles and subtasks, materialized labels before sealing roles or opened the evaluator vault, exhibited severe length-confound leakage in `answer_len_auroc` or `prompt_len_auroc`, or failed its owned gates or outside-checkout cold replay. The artifact lacks model inference, any comparative arm or baseline evaluation, and a pretraining-exposure check (explicitly marked unknown); its `complete_positive` token reflects cohort-preparation gate completion rather than scientific efficacy.

## WAS THAT CHECKED
Yes, for the cohort-preparation and sealing receipt invariants. Overlap against 56 prior public rosters (`prior_rosters_checked`, `prior_exposure_overlap_count`), narrative deduplication and token filtering (`excluded_counts`), exact class balance within every role and subtask (`role_class_counts`, `role_subtask_class_counts`), role sealing before label materialization (`roles_sealed_timestamp_ns` < `label_materialization_timestamp_ns`, `roles_sealed_before_label_access`, `evaluator_vault_unopened`), answer- and prompt-length confound AUROCs (`answer_len_auroc`, `prompt_len_auroc`), owned gates (`gate_check_summary`, `owned_statement_coverage`), and `outside_checkout_cold_replay` were all checked and passed. Non-gating repository-wide checks (`health_run`: `historical_e2e`, `repository_health`, with `affects_gate: false`) timed out without observed test failures, and the artifact intentionally omits model inference, comparative evaluation, and pretraining-exposure auditing.

## EVIDENCE
- `"task_classification": "synthesis_only"`
- `"scientific_efficacy_measured": false`
- `"inference_substrate": "authenticated_gguf_vocabulary_only"`
- `"inference_substrate_class": "no_model_load"`
- `"forward_passes": 0`
- `"generated_tokens": 0`
- `"MODEL_SPECS": []`
- `"role": "gguf_tokenizer_metadata_only"`
- `"vocab_only": true`
- `"inference_invoked": false`
- `"weights_loaded_for_inference": false`
- `"honest_verdict": "complete_positive_v853_musr_cohort_authority"`
- `"verdict_class": "positive"`
- `"musr_cohort_authority_ready_score": 1`
- `"total_item_count": 300`
- `"unique_narrative_count": 300`
- `"prior_rosters_checked": 56`
- `"prior_exposure_overlap_count": 0`
- `"pretraining_exposure_status": "unknown"`
- `"roles_sealed_before_label_access": true`
- `"roles_sealed_timestamp_ns": 2384485581155475`
- `"label_materialization_timestamp_ns": 2384485581766042`
- `"evaluator_vault_unopened": true`
- `"answer_len_auroc": 0.5307555555555555`
- `"prompt_len_auroc": 0.4798222222222222`
- `"verifier_is_oracle": false`

## RECOMMENDATION
KEEP

## experiment_10142_v853_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is an administrative milestone-reconciliation receipt making no comparative or scientific claim, so there is no scientific hypothesis to refute. Treating its administrative reconciliation status (`complete_positive_v853_reconciliation`, `reconciliation_ready_score` = 1, `paper_ready` = true) as an operational bookkeeping check, it would be refuted by non-empty `authentication_issues` or `identity_issues`, any failing owned gate check in `gate_check_summary` (including the 7 elided entries), incomplete owned statement coverage, any unmet `G1`–`G4` publication gate, or silently promoting any upstream scientific `null` (`10132`, `10136`, `10137`, `10140`) into a positive scientific result. Note that the artifact also records two timed-out non-gating repository checks in `health_run` (`historical_e2e` and `repository_health`), which are excluded from the gate by `affects_gate` = false and `gate_policy` = `current_milestone_only_v1`, and elides 7 entries in `gate_check_summary.checks` and 9 entries in `outcome_rows`.

## WAS THAT CHECKED
Yes, for the administrative reconciliation checks shown in the artifact: producer checksum and identity authentication ran (`authentication_issues` and `identity_issues` are empty), owned tests, AST importer check, ruff, and 100% statement coverage ran and passed (`gate_check_summary.checks` and `owned_statement_coverage`), `scripts/publication_gate.py --json` ran and passed `G1`–`G4` (`publication_gate_snapshot`), and the upstream scientific/offline evaluations (`mmlu_science_summary`, `twenty_benchmark_synthesis_summary`, `victris_summary`, and `10136` in `dependency_outcomes`) retain their `null` dispositions with `scientific_success_inferred` = false. No model evaluation or comparative test was run in this artifact (no model loaded, zero generated tokens, all embedded domain summaries are prior measurements). Seven entries of `gate_check_summary.checks` and nine entries of `outcome_rows` are elided in this view, and the non-gating `health_run` suites timed out rather than finishing.

## EVIDENCE
- `"claim_scope": "Administrative reconciliation only. No scientific success is inferred."`
- `"honest_verdict": "complete_positive_v853_reconciliation"`
- `"verdict_class": "positive"`
- `"inference_substrate": "no_model_load_v853_capstone"`
- `"inference_substrate_class": "no_model_load"`
- `"target_model": "not_applicable_no_model_load"`
- `"MODEL_SPECS": []`
- `"generated_tokens": 0`
- `"task_classification": "synthesis_only"`
- `"authentication_issues": []`
- `"identity_issues": []`
- `"unmet_gates": []`
- `"paper_ready": true`
- `"reconciliation_ready_score": 1`
- `"gate_policy": "current_milestone_only_v1"`
- `"upstream_affects_owned_readiness": false`
- `"upstream_blockers": []`
- `"percent": 100.0`
- `"affects_gate": false`
- `"name": "historical_e2e"`, `"exit_code": -9`, `"passed": false`, `"timed_out": true`
- `"name": "repository_health"`, `"exit_code": -9`, `"passed": false`, `"timed_out": true`
- `"current_measurement": false`
- `"scientific_success_inferred": false`
- `"preserve_source_nulls_limitations_and_claim_boundaries": true`
- `"retry_honest_null_as_win": false`
- `"Require stable G1-G4 and independent replication. Administrative readiness establishes no scientific efficacy."`
- `mmlu_science_summary`: `"disposition": "null"`, `"honest_verdict": "null"`, `"verdict_class": "null"`
- `twenty_benchmark_synthesis_summary`: `"disposition": "null"`, `"honest_verdict": "complete_null_v853_twenty_benchmark_regime_synthesis"`, `"verdict_class": "null"`
- `victris_summary`: `"disposition": "null"`, `"honest_verdict": "complete_null_victris_v54_geoca_exaul_tecp_energnn"`, `"verdict_class": "null"`

## RECOMMENDATION
KEEP
