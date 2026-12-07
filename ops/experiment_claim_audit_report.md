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
| NO_CLAIM | 2 |
| CANNOT_DETERMINE | 4 |
| SKIPPED_ALREADY_FLAGGED | 1 |

## experiment_9918_v837_tool_logits_c.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
The artifact assigns a positive verdict (`complete_positive_v837_tool_logits_c`) to a 300-item (`600:900`), 600-forward Qwen3.8-27B teacher-forced logit-extraction and T+1 spill run, but the exact empirical or operational claim and its results are cut off by truncation.

## WHAT WOULD REFUTE IT
Because the artifact text is cut off before any results, summary, or verdict-criteria fields, refutation depends on what `complete_positive_v837_tool_logits_c` is asserting:
- If it is an empirical claim about signal quality, context gain (`delta_prm_diagnostics`), or T+1 spill behavior, it would be refuted by: (1) a success criterion derived tautologically from pass completion (`absolute_metric: 1.0`) that cannot fail; (2) no improvement over a cheap baseline (such as unconditional `nll_cond_t` or token count) on labeled evaluation data (this run has `label_access_count: 0` and `evaluator_vault_opened: false`); or (3) contradictory metrics, failed gates among the 7 elided `gate_check_summary` entries, or failed/invalid rows among the 297 elided `per_unit_rows`.
- If it is strictly an unlabeled feature-extraction shard receipt (writing `features.json` for items `600:900` with no comparative claim), emitting a `complete_positive_*` verdict token for downstream aggregation would overstate a receipt artifact, and operational completeness would be refuted by missing/failed rows or failed verification checks in the truncated tail.

## WAS THAT CHECKED
No — not in the provided artifact excerpt. The JSON artifact is truncated mid-object inside `phase_intervals_s` (at key `"1435"`), omitting every top-level key alphabetically after `phase_intervals_s` (where `results`, `summary`, `spill`, `success_criteria`, or verdict rationale fields would appear). In addition, `methodology` is truncated mid-word (`...(719 chars)`) right after referencing T+1 archived prediction rows, 297 of 300 `per_unit_rows` are elided, 7 of 10 `gate_check_summary` entries are elided, and `delta_prm_diagnostics` reports no numerical values (only `"measured": true` and `"scope": "diagnostic only"`). The visible portion checks only execution and plumbing receipts (600 completed forwards on GPU1, zero generation, zero label access, `outside_checkout_cold_replay` passing, 100.0% `owned_statement_coverage`, and 3 of 10 gate checks passing, while `health_run` `repository_health` timed out with `affects_gate: false`); it lacks any visible metric table, comparator arm, or falsifiable pass/fail criterion for `complete_positive_v837_tool_logits_c`.

## EVIDENCE
- `"honest_verdict": "complete_positive_v837_tool_logits_c"`
- `"item_count": 300`, `"item_range": "600:900"`, `"live_forward_count": 600`, `"generated_tokens": 0`
- `"label_access_count": 0`, `"evaluator_vault_opened": false`
- `"inference_substrate": "live_gpu1_llama_cpp_qwen38_27b_pad512_no_generation"`, `"inference_substrate_class": "model_load_no_generation"`
- `"feature_sidecar_reference"`: `"/home/ianblenke/github.com/ianblenke/carnot/results/raw/experiment_9918_v837_tool_logits_c/1796634290083611965/features.json"`
- `"delta_prm_diagnostics"`: `"measured": true`, `"scope": "diagnostic only"`
- `"methodology"`: `"Spill uses T+1 archived prediction rows, including the same-pas...(719 chars)"`
- `"per_unit_rows"`: `"absolute_metric": 1.0`, `"status": "completed"`, `"... 297 more entries elided ..."`
- `"gate_check_summary"`: `"... 7 more entries elided ..."`
- `"outside_checkout_cold_replay"`: `"passed": true`
- `"health_run"`: `"affects_gate": false`, `"repository_health"`, `"timed_out": true`
- `"phase_intervals_s"`: `"1435"`

## RECOMMENDATION
NARROW_CLAIM

## experiment_9919_v837_tool_admission.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a dataset-admission and synthesis receipt artifact making no comparative or efficacy claim: it invokes no model, accesses no labels or gold spans, performs no training, and compares no rival arms or baselines. The only operational assertion embedded in the receipt is that the upstream Exp9914 and Exp9916–Exp9918 archives authenticate, independently recompute in float64 within `1e-12`, cover 900 non-overlapping items across splits, and publish clean admitted views; that receipt would have been falsified by a hash/authentication failure, a non-zero recomputation discrepancy exceeding `1e-12`, missing or overlapping items, evaluator vault/label access, or a failed cold replay. (The artifact intentionally lacks efficacy metrics, label evaluations, and baseline comparisons because those belong to downstream experiments consuming the admitted views.)

## WAS THAT CHECKED
Yes, for the admission-integrity checks this receipt covers: all 90 raw NPY pairs were authenticated and independently recomputed with `0.0` max absolute diff across item summaries and token traces, 900 items and token traces were verified with `0` split overlap and `0` label accesses, `owned_pytest`/`ruff`/`ast_importers` and `outside_checkout_cold_replay` passed, and `adversarial_verify.py` reported `0` flags (note that the non-gating `health_run` full-suite `repository_health` check timed out at 120s with `affects_gate: false`). No comparative or predictive efficacy checks were run because none are claimed.

## EVIDENCE
- `"task_classification": "synthesis_only"`
- `"honest_verdict": "complete_positive_v837_tool_admission"`
- `"tool_admission_ready_score": 1`
- `"inference_substrate_class": "no_model_load"`
- `"operation": "authenticated_archived_tensor_reduction"`
- `"model_invoked": false`
- `"evaluator_vault_opened": false`
- `"label_access_count": 0`
- `"training_started": false`
- `"small_ebm_training"` with `"performed": false`
- `"diagnostic_schema"` containing `"diagnostic_only": true`, `"efficacy_measured": false`, `"gold_spans_accessed": false`, and `"Contrastive Grounding Margin: mean(-delta_nll_ctx_t); diagnostic only"`
- `"item_count": 900`, `"instance_id_overlap_count": 0`, `"raw_pairs_recomputed": 90`, `"token_trace_verified_count": 900`
- `"max_abs_recompute_diff": 0.0`, `"max_abs_token_recompute_diff": 0.0`, `"max_abs_token_trace_recompute_diff": 0.0`
- `"outside_checkout_cold_replay"` with `"passed": true`
- `"health_run"` with `"affects_gate": false`, `"timeouts"`, `"repository_health"`, `"timed_out": true`

## RECOMMENDATION
KEEP

## experiment_9920_v837_tool_prospective_energy.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
The mechanical pre-pass reports `honest_verdict = "complete_positive_v837_tool_prospective_static"` for this prospective static tool-output experiment, but the artifact is truncated before the claim statement, primary evaluation metrics, gate definitions, or winning arm appear.

## WHAT WOULD REFUTE IT
Any primary result showing that the claimed winning arm fails to beat the strongest non-energy rival (`probability_length_rich`) or `length_only` on the held-out evaluation split, ties a trivial comparator, or derives its success criterion circularly from the method's own score would refute a `complete_positive` verdict. In particular, the artifact lacks the primary comparison table, gate thresholds, and row-level validity flags needed to check whether standalone energy arms lose to `probability_length_rich` (as they do on accepted error counts in the diagnostic `cfc_pac_cal240_summary`: 8/52 for `kan_tsl_energy` and `localized_contrastive_energy` and 10/64 for `svgp_kan_energy` vs. 4/51 for `probability_length_rich` and 4/56 for `combined_rich`), whether any TEST300 split was leaked before evaluation (`access_audit` lacks a `test300` phase), or whether invalid or missing-key rows were counted in the headline metric.

## WAS THAT CHECKED
No. The artifact JSON is sorted alphabetically by top-level key and is truncated mid-string inside `citeguard_window_ebh_cal240_summary.token_arms.token_prob_entropy_temporal.within_document[0]`, omitting every key after `citeguard_window_ebh_cal240_summary`—including the primary evaluation metrics, arm comparisons, row validity flags, and the `honest_verdict` justification itself. The only two summary blocks visible before truncation (`cfc_pac_cal240_summary` and `citeguard_window_ebh_cal240_summary`) are explicitly non-headline diagnostics (`diagnostic_only: true`, `target_certificate_claimed: false`) in which every group is uncertified (`certified: false`) and every BH/BY/e-BH test reports `guarantee_established: false` and `threshold: null`. While `access_audit` checks that CAL240 was not touched before freezing heads (`train360_fit` -> `all_heads_and_choices_frozen` -> `cal240_certification`), it lacks any `test300` audit entry, and without the truncated remainder of the artifact it is impossible to determine whether refutation of the primary claim was possible, tested, or occurred.

## EVIDENCE
- `"MODEL_SPECS": []`
- `"arm_count": 17`
- `"phase": "train360_fit"`, `"phase": "all_heads_and_choices_frozen"`, `"cal240_touched_before_cert": false`, `"phase": "cal240_certification"`, `"cal240_touched_before_pure_cert": false`
- `"cfc_pac_cal240_summary"`, `"diagnostic_only": true`, `"target_certificate_claimed": false`, `"certified": false`
- `"citeguard_window_ebh_cal240_summary"`, `"guarantee_established": false`, `"threshold": null`, `"exchangeability_established": false`, `"token_independence_established": false`
- `"item_id": "lettucedetect-tool-output:train:88`

## RECOMMENDATION
ADD_MISSING_CONTROL

## experiment_9921_v837_tool_shifted_self_learning.json

**SKIPPED_ALREADY_FLAGGED**

## experiment_9922_v837_tool_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
Based on the mechanical pre-pass (`honest_verdict = "complete_null_v837_tool_decision_audit"`), the headline claim is a complete null result for the v837 tool decision audit, though the exact claim and verdict fields are cut off from the truncated artifact text.

## WHAT WOULD REFUTE IT
A full-corpus evaluation combining the 150 hallucinated items with the 150 faithful items in which a candidate arm produces non-empty accept/reject decisions, achieves a valid AUROC and selective accepted-error/coverage improvement, and beats serious baselines (such as `length_only`, `probability_length_rich`, or `legacy_raw_energy`) under the bootstrap test with confidence intervals excluding zero; alternatively, evidence that the decision thresholds were set so that no arm could ever accept or reject any item (making a null outcome inevitable by construction). The excerpt lacks all top-level keys after `category_slices`, including overall full-corpus arm metrics, faithful-class evaluations, bootstrap test results, decision-threshold and split provenance, row validity flags, and the `honest_verdict` or summary block.

## WAS THAT CHECKED
No—not in the provided excerpt. The artifact is truncated mid-value inside `category_slices.subcategory.section.arms.general_transfer`. Every visible slice (`contradiction`, `fabricated_reference`, `unsupported_addition`, and partial `subcategory` slices) is flagged `descriptive_only: true`, contains only hallucinated items (`auroc` is `undefined_single_class`), and shows 100% abstention (`accept: 0`, `reject: 0`) across all 17 arms, while Brier scores and `probability_cut_accepted_count` still vary across arms. Because the 150 faithful items (`faithful_unclassified_count: 150`), all overall comparative metrics, bootstrap results, row validity flags, and primary decision/verdict criteria are missing due to truncation, none of the five audit checks can be completed on the primary results.

## EVIDENCE
- `"accepted_error": "undefined_no_accepted_ite` (artifact terminates mid-string inside `category_slices`)
- `"descriptive_only": true`
- `"faithful_unclassified_count": 150`
- `"hallucinated_count": 45`, `"sample_size": 45`, `"error_count": 45`
- `"hallucinated_count": 58`, `"sample_size": 58`, `"error_count": 58`
- `"hallucinated_count": 47`, `"sample_size": 47`, `"error_count": 47`
- `"auroc": "undefined_single_class"`
- `"accepted_count": 0`, `"reject_count": 0`, `"accepted_error": "undefined_no_accepted_items"`
- `"abstain": 45`, `"accept": 0`, `"reject": 0`
- `"bootstrap_draws": 10000`, `"bootstrap_tail": 0.025`
- `"MODEL_SPECS": []`
- `"probability_cut_accepted_count": 5`, `"probability_cut_accepted_error": 1.0`

## RECOMMENDATION
KEEP

## experiment_9923_v837_tool_complete_cost.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
The v837 tool-complete adaptation cost experiment achieves a `complete_positive_v837_tool_complete_cost` verdict with an adaptation cost ready score of 1 across 12 blocks on `unsloth/Qwen3.8-27B-GGUF`.

## WHAT WOULD REFUTE IT
- **Trivial or tautological pass criterion:** `adaptation_cost_ready_score` equaling 1 or `complete_positive_v837_tool_complete_cost` being triggered merely by job completion or wall-clock recording rather than a falsifiable cost-and-performance threshold, or the v837 cost/guard check failing a real budget or quality bound.
- **In-sample evaluation presented as generalization:** The positive verdict being computed on the adaptation stream (`released TRAIN360 only` / `lettucedetect-tool-output:train:*`) rather than a held-out split never shown to the learner during block updates.
- **Serious rival ties or wins:** A frozen no-adaptation baseline (zero adaptation cost) or a simpler adaptive comparator arm (such as `adaptive_kan_cl_refit`, `adaptive_probability_length_rich`, or another of the primary arms) matching or beating the claimed v837 setup on primary accuracy, calibration, or risk-per-cost metrics.
- **Invalid rows or silent key defaults:** Rows carrying a false validity flag being counted in the headline score, unmeasured components (such as `mig` or `paraphrase`) or absent keys silently evaluating to zero in the readiness score, or the v837 component interfering with learner state while claiming non-interference.

## WAS THAT CHECKED
No. The artifact JSON is truncated mid-key at `"v837_sha` inside `adaptation_guard_overhead.guard_tracks.causal_shadows`, so the entire v837 payload and every top-level section alphabetically after `adaptation_guard_overhead` are absent from the text under review:
1. **Could it have failed?** Cannot be verified: the artifact shows `adaptation_cost_ready_score` = 1 and component clocks summing to `complete_clock_s`, but lacks the formula, thresholds, pass/fail checks, and verdict-derivation block for `complete_positive_v837_tool_complete_cost` as well as the v837 track itself.
2. **Oracle / non-interference:** Pre-pass notes indicate `verifier_is_oracle = false` with no circularity flags, and the visible v825–v836 shadow blocks report non-interference with identical before/after learner hashes, but v837 and the primary scoring logic are cut off.
3. **What the model saw:** Cannot be verified: visible traces only show blocks 0–2 (with 9 subsequent blocks elided) of non-interfering diagnostic shadows over `released TRAIN360 only` (`lettucedetect-tool-output:train:*`); any held-out evaluation split is omitted by truncation.
4. **Real rival:** Cannot be verified: shadow formulas reference seven frozen/current primary arms (`adaptive_kan_cl_refit`, `adaptive_probability_length_rich`, and a frozen baseline), but no primary arm performance metrics, comparator tables, or cost-vs-quality trade-offs appear before truncation.
5. **Which rows count:** Cannot be verified: no row-level evaluation table, validity flags, or headline metric fields appear before the cutoff, and all visible tracks are explicitly diagnostic `HONEST_HEURISTIC` proxies (with `mig` and `paraphrase` marked `measured: false`).

## EVIDENCE
- Top-level model and readiness fields present: `"MODEL_SPECS"`, `"unsloth/Qwen3.8-27B-GGUF"`, `"adaptation_cost_ready_score": 1`
- Runtime accounting fields present: `"complete_clock_s": 9.531639499`, `"completed_blocks": 12`, `"component_clocks_s"`, `"learning": 8.855139144`, `"causal_shadows": 0.282753924`, `"v837": 0.257186832`
- Visible shadow blocks (`v825_shadows` through `v836_shadows_summary`) carry `"affects_predictions": false`, `"affects_updates": false`, `"non_interfering": true`, `"learner_state_hash_before": "sha256:f05a7e2465e28984810f939bf8501f89e8e38ef87f23e2901c863272cd003d5c"`, `"learner_state_hash_after": "sha256:f05a7e2465e28984810f939bf8501f89e8e38ef87f23e2901c863272cd003d5c"`, and `"... 9 more entries elided ..."`
- Visible shadow traces reference `"labels_from": "released TRAIN360 only"`, `"lettucedetect-tool-output:train:5627"`, `"selected_from_past": "adaptive_kan_cl_refit"`, and `"selected_from_past": "adaptive_probability_length_rich"`
- Artifact text terminates verbatim at `"v837_sha`

## RECOMMENDATION
ADD_MISSING_CONTROL

## experiment_9924_v837_tool_rust_parity.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
The standalone Rust implementation (`contrastive_energy_9924`) achieves float64 numerical parity and 100% decision agreement with the Python reference across all 900 tool-output items, 17 item heads, and 4 temporal token heads (with milestone-scoped tests/lints passing, zero unsafe blocks, and a descriptive ~3.16x single-batch CPU speedup).

## WHAT WOULD REFUTE IT
Any material divergence between the compiled Rust binary's predictions and the Python reference on the 900 replayed items across the 17 item heads or 4 token heads: specifically, `decision_agreement_rate` or any per-head `agreement_rate` / `dscp_decision_agreement_rate` below `1.0`, score or DS-CP p-value discrepancies above float64 rounding tolerance (rather than machine-epsilon `1e-16`–`1e-15`), a failed or non-executed Rust binary run, missing splits/heads among the 900 items, or failure of the current-milestone test/clippy/unsafe-code gates. Note that the artifact does not claim LLM inference or ML generalization (`no_model_load`), and does not break out separate per-procedure parity sub-metrics in `parity_breakdown` for every conformal procedure named in `methodology` (beyond DS-CP and overall head-level `agreement_rate`), nor does it claim whole-repository health (`health_run` records pre-existing failures outside the current milestone gate).

## WAS THAT CHECKED
Yes. The compiled Rust release binary (`target/release/contrastive_energy_9924`) was executed against `operands.json` to emit `rust_predictions.json` (`current_work_receipts`), and its outputs were compared against the Python reference across all 21 heads (all 17 item heads and all 4 token heads) and all 3 splits (`TRAIN360`: 360, `CAL240`: 240, `TEST300`: 300; total 900 items matching `item_count` and `per_unit_rows.row_count`) in `parity_breakdown`. Refutation was genuinely possible rather than true by construction: non-zero machine-epsilon differences across heads and splits (`6.94e-17` to `8.88e-16` on scores, `9.99e-16` to `1.44e-15` on DS-CP p-values) and a 1-step tie-break `max_abs_rank_diff` of `0.008264462809917439` on `kan_tsl_energy` and `svgp_kan_energy` (with `agreement_rate: 1.0` and `dscp_decision_agreement_rate: 1.0`) show that Python and Rust ran independent float64 computations and did not fail decision parity. Headline aggregates (`max_abs_prob_diff_all_heads`, `max_abs_token_score_diff`, `decision_agreement_rate`, `observed_speedup_ratio`) match the underlying `parity_breakdown` and batch timing fields exactly, and `timing_scope` explicitly qualifies the speedup as single-batch and descriptive only. Current-milestone gates (`gate_policy: "current_milestone_only_v1"`) passed (`owned_pytest`, `ruff`, `format`, `cargo_clippy_passed`, `cargo_test_passed`, 100% `owned_statement_coverage`, 0 unsafe blocks); repository-wide legacy checks in `health_run` (`historical_workspace_fmt`, `historical_library_clippy`, `historical_cargo_test`, `repository_health`) failed and timed out, which is disclosed with `affects_gate: false` and does not refute parity of the v837 Rust binary. What the artifact lacks is per-procedure sub-keys in `parity_breakdown` for non-DS-CP methods (SCRC/SAFER/SCoRE, FST-CP, CFC-PAC, CiteGuard BH/BY, e-Closure) and raw-unreconstructed DS-CP CAL residual operands (which `methodology` notes were recovered from sealed TRAIN/CAL rank equations before feeding both implementations).

## EVIDENCE
- `honest_verdict`: `"complete_positive_v837_tool_rust_parity"`, `verdict_class`: `"positive"`, `tool_rust_parity_ready_score`: `1`
- `inference_substrate_class`: `"no_model_load"`, `verifier_is_oracle`: `false`, `label_access_count`: `0`, `generated_tokens`: `0`
- `operation`: `"f64_item_token_parity"`, `name`: `"rust_evaluation"`, `exit_code`: `0`, `passed`: `true`, `wall_time_s`: `1.5181852660607547`
- `item_count`: `900`, `row_count`: `900`, `head_count`: `17`, `token_head_count`: `4`
- `decision_agreement_rate`: `1.0`, `agreement_rate`: `1.0`, `dscp_decision_agreement_rate`: `1.0`
- `max_abs_prob_diff_all_heads`: `8.881784197001252e-16` (matching `svgp_kan_energy` `max_abs_score_diff`: `8.881784197001252e-16`)
- `max_abs_token_score_diff`: `3.3306690738754696e-16` (matching `token_prob_entropy_temporal` `max_abs_score_diff`: `3.3306690738754696e-16`)
- `readme_combined_transfer` `max_abs_dscp_pvalue_diff`: `1.4432899320127035e-15`; `legacy_token_contrastive_energy` `max_abs_score_diff`: `6.938893903907228e-17`
- `kan_tsl_energy` and `svgp_kan_energy` `max_abs_rank_diff`: `0.008264462809917439` alongside `max_abs_score_diff`: `2.220446049250313e-16` and `8.881784197001252e-16`
- `python_batch_ms`: `3674.423051998019`, `rust_batch_ms`: `1162.867414`, `observed_speedup_ratio`: `3.1597953539336334`, `timing_scope`: `"single CPU scoring batch, excluding JSON IO/process startup; descriptive only"`
- `gate_policy`: `"current_milestone_only_v1"`, `cargo_clippy_passed`: `true`, `cargo_test_passed`: `true`, `rust_unsafe_blocks_count`: `0`, `percent_covered`: `100.0`
- `health_run` `affects_gate`: `false`, `failed`: `"historical_workspace_fmt"`, `"historical_library_clippy"`, `"historical_cargo_test"`, `"repository_health"`

## RECOMMENDATION
KEEP

## experiment_9925_v837_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
There is no comparative or scientific claim to refute: the artifact is an administrative milestone reconciliation and receipt (`synthesis_only`, zero model loads, zero forward calls, zero effective independent groups). Its administrative reconciliation status (`complete_positive_v837_reconciliation`) would be refuted by non-empty `authentication_issues`, `identity_issues`, or `missing_upstream_slots`, a failed owned-code validation gate or non-empty `unmet_gates`, or silent upgrading of upstream scientific `null`/`blocked` dispositions (such as `tool_science`, `victris_v38`, `publication`, or `shifted_learning`) into scientific wins. Because it is a synthesis receipt rather than an experiment, it lacks any model evaluation, comparator arm, or held-out scientific test.

## WAS THAT CHECKED
Yes, for the administrative reconciliation checks: input SHA-256 authentication (`authentication_issues`, `preconditions_checked.authenticated_inputs`), upstream slot coverage (`preconditions_checked.missing_upstream_slots`, `sample_size_budget`), slot identity matching (`identity_issues`, `outcome_rows`), owned-code checks (`gate_check_summary`, `owned_statement_coverage`), and the external publication gate snapshot (`publication_gate_snapshot`) were all checked and passed, while upstream scientific nulls (`tool_science_summary`, `victris_summary`, `continuation_decisions.publication`) and the blocked producer (`shifted_learning_summary`, carrying upstream `flagged_adversarial: true` and `TAUTOLOGY` flags in `corrigendum_pending`) were preserved with `scientific_success_inferred: false` and `current_science_paper_ready: false`. Non-gating `health_run` checks (`historical_e2e` and `repository_health`) were run and timed out (`exit_code: -9`, `passed: false`, `affects_gate: false`). Note that 10 of 13 entries in `outcome_rows`/`per_unit_rows`/`rows` and 7 of 10 entries in `gate_check_summary` are elided in the displayed excerpt. No scientific or comparative claim was tested because none is made.

## EVIDENCE
- `"claim_scope": "Administrative reconciliation only; no scientific success inferred."`
- `"task_classification": "synthesis_only"`
- `"inference_substrate": "no_model_load_v837_capstone"`
- `"target_model": "not_applicable_no_model_load"`
- `"honest_verdict": "complete_positive_v837_reconciliation"`
- `"verdict_class": "positive"`
- `"current_science_paper_ready": false`
- `"operation": "authenticate_and_reconcile_twelve_upstream_slots"`
- `"forward_calls": 0`, `"generated_tokens": 0`, `"model_loads": 0`
- `"effective_independent_groups": 0`, `"unit": "administrative outcome slots"`
- `"authentication_issues": []`, `"identity_issues": []`, `"missing_upstream_slots": []`, `"unmet_gates": []`
- `"current_measurement": false`, `"scientific_success_inferred": false`
- `"savings_claim": null`, `"timing_is_gate": false`, `"timings_affect_gate": false`
- `"disposition": "null"` (`tool_science`, `victris_v38`, `publication`), `"disposition": "blocked"` (`shifted_learning`), `"retry_honest_null_as_win": false`
- `"affects_gate": false`, `"timed_out": true`, `"exit_code": -9` (`health_run`)

## RECOMMENDATION
KEEP
