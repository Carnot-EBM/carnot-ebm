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

## experiment_9801_v828_prospective_decision_audit.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
On a sealed, prospective, one-shot audit of 300 independent HaluEval test queries, neither the static localized contrastive energy arm nor the online adaptive arms (`adaptive_localized_energy`, `adaptive_scale_bias`) achieved a statistically reliable generalization advantage over their preregistered controls, yielding a complete null (`complete_null_v828_decision_audit`, `independent_generalization_score = 0`).

## WHAT WOULD REFUTE IT
This null verdict would be refuted by any of the following in the artifact's own data: (1) the static treatment arm (`localized_contrastive_energy`) or either gated online treatment arm (`adaptive_localized_energy`, `adaptive_scale_bias`) achieving a paired-bootstrap 95% CI strictly above zero on AUROC and Brier against its preregistered/fair rival controls (`probability_length_rich`, `energy_donor`, or `adaptive_probability_length_rich`) with defined, acceptable accepted risk; (2) evidence that seals were authenticated after labels were opened or that models were refit on TEST300; or (3) silent coercion of undefined accepted error (`0` accepted items) to `0.0` or exclusion of valid rows. Note that the artifact excerpt is truncated after `preconditions_checked.static_seal_authenticated`, so any top-level static arm summary table and the explicit gate-threshold rules for `online_arm_signal` are absent from the excerpt, though the full-sample bootstrap contrasts and all three tertiles (covering all 300 items) are present.

## WAS THAT CHECKED
Yes, across all five review criteria.
1. Refutation was genuinely possible: the corpus is non-degenerate (300 independent queries, 44 errors across short/medium/long tertiles: 9, 17, and 18 errors) and evaluated with 10,000 shared paired-bootstrap draws. All static arms abstained on all 300 items across all three tertiles (`accepted_count = 0`, `undefined_no_accepted_items`, explicitly barred from passing), and even on continuous scores `localized_contrastive_energy` had negative point estimates versus `probability_length_rich` and `energy_donor`, tied `prevalence` on AUROC (`0.0`), and lost significantly to `combined_rich`. Both online treatments accepted items (68 and 13) and beat the severely miscalibrated `frozen_ragtruth_prior` (`brier = 0.5927`) on Brier, but failed to beat it on AUROC (`adaptive_scale_bias` tied exactly at `0.0`; `adaptive_localized_energy` CI straddled zero) and failed to beat the real adaptive rival `adaptive_probability_length_rich` on either AUROC or Brier (all four 95% CIs straddled zero), so marking both `online_arm_signal` flags `false` is faithful rather than overlooking a real win.
2. Oracle independence: confirmed by pre-pass (`verifier_is_oracle = false`) and external opened test labels (`opened_labels_reference`).
3. Held-out / no leakage: seal authentication (`authentication_monotonic_timestamp_ns`) preceded label opening (`label_open_monotonic_timestamp_ns`), with `no_model_load = true`, `model_invoked = false`, `generated_tokens = 0`, and `small_ebm_training.performed = false`.
4. Real rivals: strong controls (`probability_length_rich`, `energy_donor`, `combined_rich`, `adaptive_probability_length_rich`) are included and tie or beat the treatment arms; beating the weak `frozen_ragtruth_prior` on Brier alone was not counted as a positive signal.
5. Row accounting: all 300 queries are accounted for across tertiles (`100 + 100 + 100 = 300`, `9 + 17 + 18 = 44` errors); descriptive slices, CRC heuristics, deferred leads, and the timed-out repo-wide `health_run` (`repository_health`) are explicitly marked `descriptive_only = true` or `affects_gate = false`; undefined accepted risk is preserved as `"undefined_no_accepted_items"` rather than read as zero. (As noted above, keys following `preconditions_checked.static_seal_authenticated` are absent due to truncation.)

## EVIDENCE
- `"honest_verdict": "complete_null_v828_decision_audit"`, `"independent_generalization_score": 0`, `"audit_complete_score": 1`
- `"online_arm_signal"`, `"adaptive_localized_energy": false`, `"adaptive_scale_bias": false`
- `"authentication_monotonic_timestamp_ns": 1703780205874333`, `"label_open_monotonic_timestamp_ns": 1703780211157006`
- `"admission_authenticated": true`, `"independent_query_unit": true`, `"no_model_load": true`, `"no_producer_imports": true`, `"online_seal_authenticated": true`, `"preregistered_protocol_authenticated": true`, `"static_seal_authenticated": true`, `"model_invoked": false`, `"generated_tokens": 0`, `"performed": false`
- `"sample_size": 300`, `"error_count": 44`, `"accepted_count": 0`, `"accepted_error": "undefined_no_accepted_items"`, `"Undefined accepted risk cannot pass."`
- Static `"paired_bootstrap_contrasts"` for `"treatment": "localized_contrastive_energy"`:
  - vs `"control": "probability_length_rich"` (`"fair_primary": true`, `"preregistered_gate_control": true`): AUROC `"point": -0.06889204545454541`, `"lower": -0.17264431347214504`, `"upper": 0.03349997192325356`; Brier `"point": -0.0012903992255299257`, `"lower": -0.008054153569542633`, `"upper": 0.0055496760300694555`
  - vs `"control": "energy_donor"` (`"preregistered_gate_control": true`): AUROC `"point": -0.042347301136363646`, `"lower": -0.14690765207782736`, `"upper": 0.06398862368100648`; Brier `"point": -0.0021173951740769414`, `"lower": -0.00819711491359899`, `"upper": 0.003904749705748256`
  - vs `"control": "prevalence"`: AUROC `"point": 0.0`, `"lower": -0.10148707184439243`, `"upper": 0.10110723605727301`
  - vs `"control": "combined_rich"`: AUROC `"point": -0.09730113636363635`, `"lower": -0.18950395979418522`, `"upper": -0.008053114456481611`
- Online `"online_bootstrap_contrasts"`:
  - `"treatment": "adaptive_localized_energy"` vs `"control": "adaptive_probability_length_rich"`: AUROC `"point": 0.07270951704545459`, `"lower": -0.02695599912581047`, `"upper": 0.17315311114810733`; Brier `"point": 0.0016256236035999128`, `"lower": -0.011194257208828507`, `"upper": 0.014963811704898324`
  - `"treatment": "adaptive_scale_bias"` vs `"control": "adaptive_probability_length_rich"`: AUROC `"point": 0.06463068181818188`, `"lower": -0.061798319247950255`, `"upper": 0.19153915935209478`; Brier `"point": 0.008167257254018762`, `"lower": -0.00453452888131827`, `"upper": 0.020951081896661308`
  - `"treatment": "adaptive_localized_energy"` vs `"control": "frozen_ragtruth_prior"`: AUROC `"point": 0.008078835227272707`, `"lower": -0.12605861839627078`, `"upper": 0.14108581145479765`; Brier `"point": 0.4595831824138054`, `"lower": 0.4012693294427014`, `"upper": 0.5144727895884947`
  - `"treatment": "adaptive_scale_bias"` vs `"control": "frozen_ragtruth_prior"`: AUROC `"point": 0.0`, `"lower": 0.0`, `"upper": 0.0`; Brier `"point": 0.4661248160642243`, `"lower": 0.4097515001912947`, `"upper": 0.5191846005401505` (against `"frozen_ragtruth_prior"` `"brier": 0.5927396491282866`)
- `"descriptive_only": true`, `"affects_gate": false`

## RECOMMENDATION
KEEP

## experiment_9802_v828_complete_cost.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
Under the explicitly restricted scope of native probability parity and measured service/adaptation cost (with no TEST efficacy or local external-hardware speedup claims), the live GPU `Qwen3.8-27B` Q4_K_M evaluation achieves exact cross-process and expected probability parity across three sequential fresh processes while fully accounting for warm-uncached, cached-head-only, cold-load, and durable adaptation/guard costs without test-label leakage or guard interference.

## WHAT WOULD REFUTE IT
Any of the following observations in the artifact's own data would falsify the headline claim:
1. Cross-process probability divergence (`max_cross_process_prob_diff > 0.0`) or mismatch against expected probabilities (`exact_expected_match_rate < 1.0`) across the three fresh GPU processes.
2. Failed, cancelled, or missing live GPU model loads or forward passes, or absence of live GPU execution telemetry.
3. Unreconciled or missing service/adaptation timing clocks, or a claim of local speedup/efficacy unsupported by controls (e.g., claiming cached-head-only scoring or external hardware estimates as local end-to-end speedup).
4. Adaptation integrity failures: guard interference (`noninterference` false), checkpoint readback mismatch (`readback_exact` false), or any access to sealed TEST labels (`test_label_access_count > 0`).
5. Failure of the experiment's owned code/verification gates (`owned_pytest`, `ruff`, coverage) or exclusion of failed runtime rows from summary metrics.

## WAS THAT CHECKED
Yes.
- Cross-process parity and live execution were checked in `current_work_receipts`, `runtime_evidence`, `gpu_telemetry`, and `per_unit_rows`: three distinct sequential processes (`pid` 876013, 876765, 877589) each acquired a GPU1 lease, loaded `Qwen3.8-27B-Q4_K_M` cold (7.43–7.72 s; VRAM rising from 4 MB to ~16.7 GB), completed 200 live teacher-forced forward passes with 0 failures (`n: 300` per boundary in `rows`), and produced bit-for-bit identical 16-head probability vectors across processes (`max_cross_process_prob_diff: 0.0`, `exact_expected_match_rate: 1.0`). Note that the artifact excerpt does not include the external expected-probability reference table itself and elides most of the 600 per-unit rows (truncating inside process 2), though cross-process parity is directly observable on the shown rows across all three processes.
- Service cost accounting and non-overclaiming were checked in `rows`, `per_unit_rows`, `cold_model_load_timings_s`, `amdahl_ceiling_summary`, and `external_hardware_operation_map`: component clocks sum exactly to `complete_clock_s`, warm-uncached vs. cached-head-only boundaries are explicitly separated (with `cached feature scoring invokes no model`), and both Amdahl ceilings and external hardware leads explicitly set `local_speedup_claim: false`.
- Durable adaptation cost and isolation were checked in `adaptation_guard_overhead`: all 10 component wall and CPU clocks reconcile to `complete_clock_s: 4.422 s` (transparently showing `directory_fsync` dominates at `4.154 s`), with `noninterference: true`, `readback_exact: true`, `test_label_access_count: 0`, and genuine accept/reject block decisions across 75 updates.
- Owned code gates were checked in `gate_check_summary` and `owned_statement_coverage` (`owned_pytest`, `coverage_combine`, `ruff` all passed; 100% statement coverage on owned files). The repository-wide `health_run` (`pytest tests/python -q`) timed out at 600 s (`exit_code: -9`, `passed: false`), but it is explicitly excluded from the milestone gate (`affects_gate: false`, `gate_policy: "current_milestone_only_v1"`) and does not contradict the parity or cost measurements.

## EVIDENCE
- `"honest_verdict": "complete_positive_v828_complete_cost"`
- `"claim_scope": "native probability parity and measured service cost only; no TEST efficacy or local external-hardware acceleration claim"`
- `"exact_expected_match_rate": 1.0`
- `"max_cross_process_prob_diff": 0.0`
- `"cost_inventory_ready_score": 1`
- `"adaptation_cost_ready_score": 1`
- `"model_loads_completed": 1`
- `"forward_calls_completed": 200`
- `"forward_calls_failed": 0`
- `"generated_tokens": 0`
- `"boundary": "warm_uncached"`
- `"n": 300`
- `"mean_wall_time_s": 1.5219878417439758`
- `"boundary": "cached_head_only"`
- `"mean_wall_time_s": 0.0005716372048482299`
- `"local_speedup_claim": false`
- `"evidence_class": "external_estimate_only"`
- `"complete_clock_s": 4.4221506250000004`
- `"directory_fsync": 4.1538425420000005`
- `"noninterference": true`
- `"readback_exact": true`
- `"test_label_access_count": 0`
- `"scope": "five exported residual families; fifteen released blocks; descriptive shared guard bundle; no paper reproduction or coverage certificate"`
- `"name": "owned_pytest"`
- `"passed": true`
- `"percent_covered": 100.0`
- `"affects_gate": false`
- `"timed_out": true`

## RECOMMENDATION
KEEP

## experiment_9803_v828_rust_energy_head_parity.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
The compiled Rust energy-head binary (`contrastive_energy_9803`) achieves float64 probability and decision parity with the Python reference implementation and sealed `TEST300` predictions across all 900 frozen feature items for both heads (`kan_tsl_energy` and `localized_contrastive_energy`), while passing current-milestone Rust/Python build and test gates with zero unsafe blocks and zero label accesses (explicitly disclaiming any efficacy, training, inference, or acceleration claim).

## WHAT WOULD REFUTE IT
Any of the following observations in the artifact would falsify the parity claim:
- Probability discrepancies exceeding float64 rounding tolerance between Rust and Python (`max_abs_prob_diff_kan_tsl` or `max_abs_prob_diff_linear`) or between Rust and sealed predictions (`sealed_test300_max_abs_diff`), e.g., due to feature-parsing, spline/linear math, or ordering bugs in the Rust binary.
- Any decision mismatch between Rust and Python (`decision_agreement_rate < 1.0`).
- Evidence that Rust and Python did not independently compute probabilities (e.g., identical echoed outputs without executing the Rust binary, or a failed Rust execution receipt).
- Current-milestone Rust/Python gate failures (`cargo_test_passed` or `cargo_clippy_passed` false, `rust_unsafe_blocks_count > 0`, or failed `owned_pytest`) or unauthorized label access (`label_access_count > 0`).
- Note on checks not directly visible: 897 of 900 rows are elided (all 3 displayed `TRAIN450` rows have `"abstain"` decisions), so the artifact does not display per-class decision counts confirming whether both sides of the decision threshold were exercised across the 900 items, nor does it include a decision-threshold boundary stress test; however, the global `<= 7.22e-16` probability error bound across all 900 items already constrains decision divergence to within machine epsilon of the threshold.

## WAS THAT CHECKED
Yes.
- Independent execution of the Rust release binary (`contrastive_energy_9803`) on `fitted_heads.json` and `static.json` is recorded in `current_work_receipts` (`exit_code: 0`, `passed: true`).
- Independent floating-point evaluation is confirmed in `per_unit_rows` / `rows`, where Rust and Python probabilities match to 1–3 float64 ULPs (non-zero differences of `2.78e-17` to `1.67e-16` in the displayed rows), ruling out trivial copying of cached values.
- Full-corpus parity across all 900 items and sealed `TEST300` replay is checked via `max_abs_prob_diff_kan_tsl` (`7.22e-16`), `max_abs_prob_diff_linear` (`2.78e-16`), `sealed_test300_max_abs_diff` (`5.55e-16`), and `decision_agreement_rate` (`1.0`).
- Preconditions and owned code gates are checked via `label_access_count` (`0`), `cargo_clippy_passed` (`true`), `cargo_test_passed` (`true`), `rust_unsafe_blocks_count` (`0`), `owned_statement_coverage` (`100.0%`), and `gate_check_summary` (`owned_pytest`, `ruff`, `format` all passed).
- Scope boundaries are explicitly respected: `observed_speedup_ratio` (`25.74x`) is disclosed in `timing_scope` as single-batch, excluding JSON IO and process startup, and descriptive only, with `methodology` explicitly disclaiming any acceleration or efficacy claim; `health_run` failures (`historical_cargo_clippy` and timed-out `repository_health`) are explicitly non-gating historical repo checks (`affects_gate: false`) under `gate_policy: "current_milestone_only_v1"`. The artifact lacks an explicit breakdown of decision counts (e.g., abstain vs. non-abstain) across the 897 elided rows.

## EVIDENCE
- `"honest_verdict": "complete_positive_v828_rust_energy_head_parity"`
- `"verdict_class": "positive"`
- `"methodology": "Deterministic CPU synthesis; frozen float64 head scoring and seal replay only. No label decoding, training, inference, efficacy or acceleration claim. All-zero probability differences and full decision agreement are expected parity outcomes."`
- `"operation": "f64_head_scoring_parity"`
- `"/home/ianblenke/github.com/ianblenke/carnot/target/release/contrastive_energy_9803"`
- `"exit_code": 0`
- `"passed": true`
- `"item_count": 900`
- `"decision_agreement_rate": 1.0`
- `"max_abs_prob_diff_kan_tsl": 7.216449660063518e-16`
- `"max_abs_prob_diff_linear": 2.7755575615628914e-16`
- `"sealed_test300_max_abs_diff": 5.551115123125783e-16`
- `"rust_parity_ready_score": 1`
- `"python_probability": 0.13607022106406239`
- `"rust_probability": 0.1360702210640624`
- `"abs_prob_diff": 2.7755575615628914e-17`
- `"label_access_count": 0`
- `"cargo_clippy_passed": true`
- `"cargo_test_passed": true`
- `"rust_unsafe_blocks_count": 0`
- `"timing_scope": "single scoring batch; excludes JSON IO and process startup; descriptive only"`
- `"affects_gate": false`

## RECOMMENDATION
KEEP

## experiment_9804_v828_halueval_dialogue_cohort_authority.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a cohort-construction, sealing, and pre-registration receipt artifact making no comparative or scientific efficacy claim; the scientific hypothesis in `preregistered_protocol` is explicitly pre-registered for future runs rather than claimed here. What would refute its operational readiness receipt (`dialogue_cohort_authority_ready_score` = 1) would be a violated cohort or sealing precondition: evaluator labels opened or derived prior to public role sealing, nonzero overlap with historical exposure or source IDs, mismatched SHA-256 preconditions, incorrect split/shard counts, model inference accidentally invoked, or failing milestone-owned test/lint/coverage gates.

## WAS THAT CHECKED
No scientific or comparative claim was tested here (no inference weights were loaded, no forward pass or generation occurred, and no efficacy metrics or baselines were evaluated). For the operational scaffolding receipt itself, yes — the artifact records matching precondition SHA-256 digests, zero prose-shingle and source-ID overlap, 900 selected items split 450/150/300 across TRAIN/CAL/TEST, public sealing completed before evaluator sealing (955.0887s vs 955.1221s), unopened evaluator labels, `vocab_only` tokenizer metadata read with zero generated tokens, and passing owned tests, ruff, AST check, and 100% owned statement coverage. Note that 8 entries of `gate_check_summary` and 897 per-unit rows are elided in the excerpt, and the separate non-gating repository-wide `health_run` timed out after 600.07s (`affects_gate` = false under `current_milestone_only_v1`).

## EVIDENCE
- `task_classification`: `"synthesis_only"`
- `inference_substrate_class`: `"no_model_load"`
- `MODEL_SPECS`: `[]`
- `generated_tokens`: `0`
- `inference_invoked`: `false`
- `inference_weights_loaded`: `false`
- `role`: `"gguf_tokenizer_metadata_only"`
- `methodology`: `"Authenticated HaluEval/dialogue text. CPU GGUF vocabulary metadata read; no inference weights loaded and exact dual-template tokenization. No forward pass or generation. Public roles sealed before evaluator label derivation; evaluator vault never opened; no detector efficacy measured."`
- `scientific_scores`: `"pre-registered only; no efficacy score measured by this authority"`
- `dialogue_cohort_authority_ready_score`: `1`
- `honest_verdict`: `"complete_positive_v828_halueval_dialogue_cohort_authority"`
- `verdict_class`: `"positive"`
- `roles_sealed_before_label_access`: `true`
- `evaluator_labels_unopened`: `true`
- `public_sealed`: `955.0886779499706`
- `evaluator_sealed`: `955.1221385360695`
- `prose_shingle_overlap_count`: `0`
- `source_id_overlap_count`: `0`
- `item_count`: `900`
- `gate_policy`: `"current_milestone_only_v1"`
- `affects_gate`: `false`

## RECOMMENDATION
KEEP

## experiment_9805_v828_dialogue_logits_a.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a shard data-collection and integrity receipt artifact that makes no comparative, predictive, or efficacy claim (it does not open labels, run a model-vs-baseline comparison, or score candidate quality). There is no scientific claim to refute; what would falsify its operational collection-readiness receipt is any failed or missing forward pass (fewer than 600 collection forwards plus 10 spot-check forwards, or any non-zero failure count), non-zero numerical drift across the five end-of-shard repeat spot-checks, unintended token generation or label file access, incomplete per-unit rows, or failure of owned validation gates. Because the artifact lacks label access, comparator arms, and downstream evaluation metrics, it cannot support any efficacy or generalization claim if consumed as one downstream.

## WAS THAT CHECKED
Yes for the operational collection-integrity and determinism checks; no for any comparative or efficacy checks (none are claimed). Specifically:
- Forward completion and substrate compliance are checked in `current_work_receipts` (`610` of `610` forwards completed with `0` failures, `0` generated tokens) and top-level fields (`item_count` 300, `forward_count` 600, `spot_check_forward_count` 10, `measurement_error` null, `label_access_count` 0, `label_files_unopened` true).
- Bit-exact repeatability is checked in `spot_check_rows` (five end-of-shard repeats at selection orders 0, 60, 120, 180, 240, all passing with `0.0` max absolute logit error).
- Code/test gates for the milestone are checked in `gate_check_summary` (`owned_pytest`, `ruff`, `format` passed; note 7 of 10 gate entries and 297 of 300 `rows`/`per_unit_rows` are elided in this summary view).
- The separate repository-wide `health_run` (`repository_health`) timed out at 600s, though it is marked `affects_gate: false` under `gate_policy: "current_milestone_only_v1"`.

## EVIDENCE
- `methodology`: `Readiness describes collection integrity; no efficacy claim.`
- `honest_verdict`: `complete_positive_v828_dialogue_logits_a`
- `verdict_class`: `positive`
- `dialogue_logits_a_ready_score`: `1`
- `label_access_count`: `0`
- `label_files_unopened`: `true`
- `generated_tokens`: `0`
- `inference_substrate_class`: `model_load_no_generation`
- `item_count`: `300`, `forward_count`: `600`, `spot_check_forward_count`: `10`
- `forward_calls_attempted`: `610`, `forward_calls_completed`: `610`, `forward_calls_failed`: `0`
- `measurement_error`: `null`
- `spot_check_max_abs_logit_error`: `0.0`, `spot_check_rows` (`max_abs_logit_error`: `0.0`, `passed`: `true`)
- `status`: `completed`, `absolute_metric`: `1.0`
- `shard_feature_table_reference`, `raw_pair_manifest_reference`, `work_reference`
- `gate_policy`: `current_milestone_only_v1`, `health_run` (`affects_gate`: `false`, `timed_out`: `true`, `repository_health`)

## RECOMMENDATION
KEEP

## experiment_9806_v828_dialogue_logits_b.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a data-collection and readiness receipt artifact (extracting full-vocabulary dual-pass logits for 300 HaluEval dialogue items on shard B) rather than a comparative or efficacy experiment, so comparative-claim refutations (baseline comparisons, held-out generalization, or oracle circularity) do not apply. The artifact lacks comparator arms, ground-truth label evaluation, and efficacy metrics by design. What would refute its operational collection-integrity receipt would be failed or missing forward passes (`forward_calls_failed` > 0 or fewer than 600 collection + 10 spot-check forwards), non-zero logit drift on the five end-of-shard determinism repeats (`spot_check_max_abs_logit_error` > 0.0 or any `spot_check_rows` entry with `passed` false), any label access or token generation (`label_access_count` > 0, `label_files_unopened` false, or `generated_tokens` > 0), incomplete item rows, or a non-null `measurement_error`.

## WAS THAT CHECKED
Yes, for collection integrity and operational preconditions: forward-pass completion (610 attempted, 610 completed, 0 failed across 600 collection and 10 spot-check forwards), zero generation, zero label access, 30 archived raw pairs, GPU memory telemetry, owned tests/linting, and five end-of-shard repeatability spot-checks (selection orders 0, 60, 120, 180, and 240, all passing with 0.0 max absolute logit error) were checked in the artifact and all passed. Note that two unrelated repository-wide `health_run` suites (`e2e_018_021` and `repository_health`) timed out, marked non-gating (`affects_gate` false under `current_milestone_only_v1`). Comparative efficacy, rival baselines, and held-out label scoring were not checked because this artifact does not open labels or make an efficacy claim.

## EVIDENCE
- `methodology`: `"Live frozen GPU1 Qwen3.8-27B full-vocabulary dual-pass logits; literal sealed conditional knowledge/dialogue/response and unconditional Assistant response templates; right pad512, memory_clear before every forward, zero generation and label access; exact Exp9804 float64 vectors; every tenth item archived; five end-of-shard repeats. Readiness describes collection integrity; no efficacy claim."`
- `honest_verdict`: `"complete_positive_v828_dialogue_logits_b"`, `verdict_class`: `"positive"`, `dialogue_logits_b_ready_score`: `1`
- `label_access_count`: `0`, `label_files_unopened`: `true`, `generated_tokens`: `0`, `inference_substrate_class`: `"model_load_no_generation"`
- `item_count`: `300`, `forward_count`: `600`, `spot_check_forward_count`: `10`, `raw_pair_archive_count`: `30`
- `forward_calls_attempted`: `610`, `forward_calls_completed`: `610`, `forward_calls_failed`: `0`, `model_loads_completed`: `1`
- `spot_check_max_abs_logit_error`: `0.0`, `measurement_error`: `null`, `verifier_is_oracle`: `false`
- `health_run` -> `affects_gate`: `false`, `timeouts`: `"e2e_018_021"`, `"repository_health"`, `gate_policy`: `"current_milestone_only_v1"`

## RECOMMENDATION
KEEP

## experiment_9807_v828_dialogue_logits_c.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a data-collection and execution receipt artifact for shard C logit extraction, making no comparative or efficacy claim (it evaluates zero labels, has no comparator arms or baselines, and explicitly states that readiness describes collection integrity with no efficacy claim). Only its operational receipt of clean, deterministic shard collection could be falsified—specifically by incomplete items or failed forward passes, nonzero label access or token generation, missing raw-pair archives, non-zero end-of-shard repeat logit drift (`max_abs_logit_error > 0.0`), or failing owned validation gates.

## WAS THAT CHECKED
Yes, for operational collection integrity (no comparative baseline or held-out efficacy evaluation is present because none is claimed). In `current_work_receipts`, `invocation_counts` confirms all 610 forward calls completed (600 collection + 10 spot-check) with 0 failures and 0 generation calls, alongside GPU memory telemetry showing the 27B model loaded on GPU 1. `preconditions_checked` and top-level counters confirm zero label access (`label_access_count` = 0, `label_files_unopened` = true), `item_count` = 300, `raw_pair_archive_count` = 30, and `measurement_error` = null. `spot_check_rows` verifies 5 end-of-shard repeats (selection orders 0, 60, 120, 180, 240) all passed with `max_abs_logit_error` = 0.0. In `gate_check_summary`, shown owned gates (`owned_pytest`, `ruff`, `format`) passed with 100.0% owned statement coverage; `health_run` timed out on two unrelated repo-wide suites (`e2e_018_021`, `repository_health`), which are explicitly non-gating (`affects_gate` = false under `gate_policy` = `current_milestone_only_v1`).

## EVIDENCE
- `methodology`: `"Readiness describes collection integrity; no efficacy claim."`
- `honest_verdict`: `"complete_positive_v828_dialogue_logits_c"`, `verdict_class`: `"positive"`, `dialogue_logits_c_ready_score`: `1`
- `label_access_count`: `0`, `label_files_unopened`: `true`, `generated_tokens`: `0`, `inference_substrate_class`: `"model_load_no_generation"`
- `item_count`: `300`, `forward_count`: `600`, `spot_check_forward_count`: `10`, `raw_pair_archive_count`: `30`, `measurement_error`: `null`
- `invocation_counts`: `forward_calls_attempted`: `610`, `forward_calls_completed`: `610`, `forward_calls_failed`: `0`, `generation_calls_attempted`: `0`
- `spot_check_max_abs_logit_error`: `0.0`, `spot_check_rows` (`max_abs_logit_error`: `0.0`, `passed`: `true`)
- `per_unit_rows` and `rows`: `status`: `"completed"`, `absolute_metric`: `1.0`
- `current_work_receipts`, `shard_feature_table_reference`, `raw_pair_manifest_reference`
- `gate_policy`: `"current_milestone_only_v1"`, `health_run`: `affects_gate`: `false`, `timeouts`: `["e2e_018_021", "repository_health"]`

## RECOMMENDATION
KEEP

## experiment_9808_v828_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is an administrative reconciliation receipt making no empirical or comparative scientific claim. Its narrow operational assertion—that the milestone's upstream administrative slots were authenticated, reconciled, and passed milestone-scoped owned-code checks without inferring scientific success—would be refuted if upstream slots were missing or failed authentication, if any owned-code gate (including the 7 elided entries in `gate_check_summary`) failed, if historical publication gates had unmet items, or if upstream null outcomes (such as Exp9798 or Exp9801) were silently promoted into positive scientific claims. No empirical method-versus-baseline test, held-out model evaluation, or scientific efficacy check is performed, so no scientific claim could be supported by this artifact.

## WAS THAT CHECKED
Yes, within its administrative scope. Input authentication, absence of missing upstream slots, owned tests/linter/100% owned statement coverage, and historical publication gates (G1–G4) were checked and recorded in `preconditions_checked`, `gate_check_summary`, `owned_statement_coverage`, and `publication_gates`; upstream nulls (`Exp9798`, `Exp9801`) are explicitly preserved as null in `continuation_decisions`, `outcome_rows`, and `halueval_science_summary`/`victris_summary`; and the non-gating repository-wide test run (`repository_health`) is transparently recorded as failed/timed out (`affects_gate: false`). Note that 10 of 13 rows in `outcome_rows`/`per_unit_rows`/`rows`, 7 of 10 entries in `gate_check_summary`, and the external files under `compact_table_references` and summary `measurements` are elided or referenced only by path/sha256 in this view, so their full contents are not independently visible here. No empirical comparator or model inference was checked because none was run or claimed.

## EVIDENCE
- `claim_scope`: `"Administrative reconciliation only; upstream nulls, blocks and missing measurements remain unchanged."`
- `task_classification`: `"synthesis_only"`
- `honest_verdict`: `"complete_positive_v828_reconciliation"`, `verdict_class`: `"positive"`, `reconciliation_ready_score`: `1`
- `target_model`: `"not_applicable_no_model_load"`, `inference_substrate_class`: `"no_model_load"`, `MODEL_SPECS`: `[]`
- `operation`: `"authenticate_and_reconcile_twelve_upstream_slots"`, `forward_calls`: `0`, `generated_tokens`: `0`, `model_loads`: `0`
- `current_science_paper_ready`: `false`, `scientific_success_inferred`: `false`, `current_measurement`: `false`
- `science_operands`: `independent_generalization_score`: `null`
- `sample_size_budget`: `effective_independent_groups`: `0`, `unit`: `"administrative outcome slots"`
- `continuation_decisions`: `halueval_contrastive_energy` (`disposition`: `"null"`, `source_experiment`: `9801`) and `victris_v29` (`disposition`: `"null"`, `source_experiment`: `9798`)
- `preconditions_checked`: `authenticated_inputs`: `true`, `missing_upstream_slots`: `[]`, `gate_scope`: `"current_owned_code_only"`, `gate_policy`: `"current_milestone_only_v1"`
- `health_run`: `affects_gate`: `false`, `name`: `"repository_health"`, `passed`: `false`, `timed_out`: `true`, `exit_code`: `-9`
- `publication_gates`: `name`: `"historical_publication_gates"`, `paper_ready`: `true`, `unmet_gates`: `[]`

## RECOMMENDATION
KEEP
