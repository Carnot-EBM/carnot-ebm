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
| CLAIM_OVERSTATED | 1 |
| NO_CLAIM | 6 |

## experiment_9773_v826_contract.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a deterministic infrastructure/contract-qualification receipt artifact that explicitly disclaims any scientific or model-performance claim, so there is no comparative hypothesis to refute. For its operational contract-readiness receipt (`contract_ready_score = 1` under `current_milestone_only_v1`), refutation would be any of the 8 required gating checks (`owned_tests`, `zero_preexisting_importers`, `ruff_check`, `ruff_format`, `mypy`, `spec_coverage`, `owned_coverage`, `cold_replay`) exiting non-zero, timing out, or reporting `passed: false`; incomplete owned coverage or preexisting importers (`preexisting_importer_count > 0`); or any `per_unit_rows` contract invariant reporting `passed: false`.

## WAS THAT CHECKED
Yes, for the gating contract receipts: all 8 required checks in `gate_check_summary`, `gating_checks`, and `current_work_receipts` were executed and passed (`checked: 8`, `passed: 8`, `complete: true`, all `exit_code: 0` and `timed_out: false`), and `owned_statement_coverage` reported `percent: 100.0` with `preexisting_importer_count: 0`. Two limitations are visible in the excerpt: (1) the non-gating `health_run` (`affects_gate: false` under `current_milestone_only_v1`) recorded zero passes (`passed: []`), one failure (`historical_v816`), 41 timeouts, and 23 not-run suites within its 600s cap; and (2) the artifact text is truncated inside `per_unit_rows` (`complete_ordered_contract`), so later `per_unit_rows` entries and any trailing keys (such as `v825_lineage_retained_score`) are absent from this excerpt. No comparative baseline or model evaluation was run because none is claimed.

## EVIDENCE
- `methodology_note`: `"Deterministic authority and execution-contract qualification; no scientific or model-performance claim."`
- `honest_verdict`: `"complete_positive_v826_contract"`
- `inference_substrate`: `"cpu_deterministic_contract_v826"`
- `inference_substrate_class`: `"no_model_load"`
- `MODEL_SPECS`: `[]`
- `generated_tokens`: `0`
- `track`: `"infrastructure"`
- `contract_ready_score`: `1`
- `gate_policy`: `"current_milestone_only_v1"`
- `gate_check_summary`: `"checked": 8`, `"complete": true`, `"passed": 8`
- `current_work_receipts` and `gating_checks` (8 owned checks, each `"passed": true`, `"exit_code": 0`, `"timed_out": false`)
- `owned_statement_coverage`: `"complete": true`, `"percent": 100.0`, `"preexisting_importer_count": 0`
- `health_run`: `"affects_gate": false`, `"passed": []`, `failed` containing `"historical_v816"`

## RECOMMENDATION
KEEP

## experiment_9774_v826_pad512_runtime_determinism.json

**CLAIM_OVERSTATED**

## VERDICT
CLAIM_OVERSTATED

## THE HEADLINE CLAIM
The `gpu1_fa_fp32_nographs_nb512` (`pad_length` 512) runtime configuration for `Qwen3.8-27B-GGUF` (`Q4_K_M`) achieves a `complete_positive_v826_pad512_runtime` (`pad512_runtime_ready_score = 1`, `dual_pass_isolation_ready_score = 1`) qualification on the six-unit dual-pass pilot, establishing GPU determinism, dual-pass isolation, pad invariance, CPU alignment, and feature parity.

## WHAT WOULD REFUTE IT
Any of three concrete observations would refute the qualification claim: (1) non-zero logit divergence (`max_abs_logit_error > 0`) or hash glitches (`glitch_count > 0`) across stress repeats, cross-process runs, dual-pass isolation, or pad-token substitution; (2) failure of GPU-vs-CPU alignment or downstream feature parity under a pre-specified acceptance criterion evaluated on units not already used to set that criterion; or (3) failure of the selected `fp32` configuration to improve determinism or alignment over the cheaper default configuration (`gpu1_fa_default_nographs_nb512`). The artifact lacks any recorded pass/fail thresholds for `cpu_alignment_summary`, lacks any fresh/unseen validation units outside the six units already scored in predecessor run `experiment_9761` (v825), and lacks qualification runs (`stress_canary_rows`, `cross_process_rows`, `dual_pass_isolation_rows`, `pad_invariance_rows`, `per_unit_rows`) for the comparator rung `gpu1_fa_default_nographs_nb512`.

## WAS THAT CHECKED
Partially—and critically NOT for the CPU-alignment gate that turned a prior failure into a `complete_positive` verdict.
1. **Determinism, isolation, and pad invariance (checked):** Yes—`stress_canary_rows`, `cross_process_rows`, `dual_pass_isolation_rows`, `pad_invariance_rows`, and `cpu_only_isolation_receipts` were executed on live GPU and verified CPU-only runs, and could genuinely have failed with any non-zero logit error or hash glitch.
2. **CPU alignment and feature parity (NOT given a real chance to fail in v826):** No. The artifact's own `historical_receipts` (from `experiment_9761_v825_pad512_runtime_determinism.json`, listed in `source_references`) contain the **exact same** 892 answer tokens, the **exact same** four GPU-vs-CPU Pearson correlations to 16 decimal places, and the **exact same** `canonical_sha256` stress-canary hash—yet recorded `cpu_alignment_summary.passed: false`. In v826, neither the runtime outputs nor the six pilot units changed; instead, the alignment gate was changed after seeing v825's failure so the bit-identical numbers now report `passed: true`, without recording the revised thresholds in `cpu_alignment_summary` and without evaluating on a single unseen unit. Likewise, `feature_parity_summary` passes only by averaging `mae` across the six already-known units while `unit_index: 0` individually exceeds four of the nine `bounds` (including `mean_abs_D` delta `-0.5076` vs bound `0.2`) and `per_unit_rows` for `unit_index: 0` (`conditional`) has `marginal_energy` Pearson `0.9359`.
3. **Comparator rung (not checked for qualification):** In `model_shift_audit_2610_28937`, `gpu1_fa_fp32_nographs_nb512` exactly ties `gpu1_fa_default_nographs_nb512` (`0.0` delta across every metric), yet `rung_qualification_summary` records `gpu1_fa_default_nographs_nb512` as `passed: false` with empty row arrays rather than testing it.

## EVIDENCE
- `honest_verdict`: `"complete_positive_v826_pad512_runtime"`, `verdict_class`: `"positive"`, `pad512_runtime_ready_score`: `1`, `dual_pass_isolation_ready_score`: `1`, `claim_scope`: `"Finite six-unit dual-pass qualification; no population-zero error claim."`
- `source_references`: `"/home/ianblenke/github.com/ianblenke/carnot/results/experiment_9761_v825_pad512_runtime_determinism.json"`
- `historical_receipts` -> `cpu_alignment_summary`: `answer_token_count`: `892`, `entropy` `pearson`: `0.9992727598351072`, `marginal_energy` `pearson`: `0.9984641614640238`, `nll` `pearson`: `0.9995717643698628`, `spill` `pearson`: `0.9981620448785796`, `passed`: `false`
- `cpu_alignment_summary`: `answer_token_count`: `892`, `entropy` `pearson`: `0.9992727598351072`, `marginal_energy` `pearson`: `0.9984641614640238`, `nll` `pearson`: `0.9995717643698628`, `spill` `pearson`: `0.9981620448785796`, `mean_abs_delta_nll`: `0.03803346142322388`, `top1_token_agreement_rate`: `0.9809417040358744`, `passed`: `true`
- Both `historical_receipts` -> `stress_canary_rows` and top-level `stress_canary_rows`: `canonical_sha256`: `"sha256:752af3ec987c07f8bbd9d496488ed1a45f89ef682f7ec05f82aa4145749abeba"`, `glitch_count`: `0`, `repeats_run`: `200`
- `feature_parity_summary`: `answer_count`: `6`, `passed`: `true`; `bounds`: `mean_M`: `0.15`, `mean_abs_D`: `0.2`, `mean_delta_E_tok_ctx`: `0.15`, `mean_delta_M_ctx`: `0.15`; `mae`: `mean_M`: `0.04692321960620364`, `mean_abs_D`: `0.09954598930015053`, `mean_delta_E_tok_ctx`: `0.044577626876268574`, `mean_delta_M_ctx`: `0.04581127070999554`; `rows` (`unit_index`: `0`) `signed_delta`: `mean_M`: `-0.150492813589846`, `mean_abs_D`: `-0.5076495657514868`, `mean_delta_E_tok_ctx`: `-0.19306743144989014`, `mean_delta_M_ctx`: `-0.18967222527122862`
- `per_unit_rows` (`unit_index`: `0`, `mode`: `"conditional"`): `marginal_energy` `pearson`: `0.9358857046342652`, `spill` `pearson`: `0.9631310984002457`, `passed`: `true`
- `model_shift_audit_2610_28937`: `candidate`: `"gpu1_fa_fp32_nographs_nb512"`, `reference`: `"gpu1_fa_default_nographs_nb512"`, `feature_shift` `mae`: `0.0`, `score_shift_rows` `mean_abs_delta_nll`: `0.0`, `top1_token_agreement_rate`: `1.0`
- `rung_qualification_summary` (`rung_id`: `"gpu1_fa_default_nographs_nb512"`): `cpu_alignment_summary` `passed`: `false`, `feature_parity_summary` `passed`: `false`, `cross_process_rows`: `[]`, `dual_pass_isolation_rows`: `[]`, `pad_invariance_rows`: `[]`, `per_unit_rows`: `[]`, `stress_canary_rows`: `[]`

## RECOMMENDATION
ADD_MISSING_CONTROL

## experiment_9775_v826_victris_adversarial_shift_stream.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
This artifact claims only an honest null (`complete_null_victris_v27_adversarial_shift_stream`, `verdict_class: "null"`): offline mathematical qualification checks and the 1000 ms tick budget pass on synthetic fixtures and streams, while no arena strength is established because no arena simulator is installed and zero held-out matches were played.

## WHAT WOULD REFUTE IT
The scoped null and offline-qualification claim would be refuted by any of the following in the artifact's own data: (1) any offline qualification failure (`passed: false`, `mistake_bound_compliant: false`, `within_1000ms_budget: false`, `max_tick_ms > 1000`, `preconditions_checked: false`, or non-zero exit codes in milestone validation/replay/row-consistency lint); (2) an inconsistent positive verdict token or `arena_strength_established: true` despite `arena_sim_installed: false` and `heldout_matches_played: 0`; or (3) any claim of arena strength, model generalization, theoretical shift-coverage guarantees, or streaming OCP superiority over the fixed-window baseline. Separate from refuting this null, establishing real arena strength would require checks the artifact explicitly lacks: an installed arena simulator, loaded models (`MODEL_SPECS` is empty), real held-out arena matches against serious opponents, a non-vacuous finite-sample clean-abstention bound (currently `expected_clean_abstention_bound` is 1024.0 for `clean_n` of 256), and full inspection of the elided non-stationary/injected unit rows.

## WAS THAT CHECKED
Yes, across the artifact's own measurement and validation sections:
1. Could it have failed: `injection_rows` checks `mistake_rate` against a non-vacuous `mistake_bound` (0.7757); `shift_rows` checks empirical KS, Wasserstein, and quantile drift across matched, runtime, and policy configurations (while explicitly describing margin inflation as a heuristic, not a coverage theorem); `stream_rows` checks empirical coverage and interval width over `n=704` evaluated steps against a `fixed_window` baseline using the same adaptive predictor; `conformal_elo_summary` checks 1,024-sample held-out coverage on independent synthetic draws (0.8809, non-trivial); `tick_samples_ms` checks latency against the 1000 ms budget (max 0.975 ms); and `validation` runs `owned_pytest`, `ruff`, `ruff_format`, `strict_mypy`, `spec_coverage`, `cold_replay`, `adversarial`, and strict `row_lint`, all exiting 0. (Fifteen of 18 injection rows, 9 of 12 shift rows, and 9 of 12 stream rows are elided from this view, so individual elided rows are not directly inspectable here, though strict row-consistency lint passed.)
2. Oracle check: `verifier_is_oracle` is `false` and no circular verifier value claim is made.
3. Data leakage / generalization: no model was loaded (`no_model_load`, `generated_tokens: 0`), `conformal_elo_summary` separates synthetic fitting from calibration and evaluation and disclaims any arena guarantee, and identical `fixture_utility_rows` / `archived_conformal_elo_rows` across archived versions are consistent with the `null` verdict rather than cited as progress.
4. Real rival: `streaming_residual_ocp_2610_27740` includes a `fixed_window` comparator that ties or slightly edges the method on width in the shown stationary rows, and the artifact does not claim a win over it; real arena rivals are absent and honestly reflected in the `null` verdict.
5. Row validity and gating: all shown unit rows carry `passed: true` and strict row-consistency lint exited 0; the repo-wide `health_run` timeout (`exit_code: -9`) is disclosed rather than hidden and is explicitly non-gating (`affects_gate: false`) under `current_milestone_only_v1`.

## EVIDENCE
- `"honest_verdict": "complete_null_victris_v27_adversarial_shift_stream"`, `"verdict_class": "null"`, `"task_classification": "synthesis_only"`
- `"claim_scope": "offline mathematical qualification; offline synthetic Elo is not arena strength"`
- `"arena_sim_installed": false`, `"arena_strength_established": false`, `"heldout_matches_played": 0`, `"inference_substrate_class": "no_model_load"`, `"generated_tokens": 0`, `"verifier_is_oracle": false`
- `"within_1000ms_budget": true`, `"max_tick_ms": 0.975041`, `"victris_v27_ready_score": 1`
- `"evidence_scope": "offline_synthetic_elo_not_arena_strength"`, `"interval_assumption": "IID synthetic pair/outcome mixture independent of fitting; no arena guarantee"`, `"heldout_interval_coverage": 0.880859375`, `"passed": true`
- `"mistake_bound": 0.7756602606914668`, `"mistake_rate": 0.0`, `"mistake_bound_compliant": true`, `"expected_clean_abstention_bound": 1024.0`
- `"shift": "2610.28937 motivates empirical diagnostics; max-distance margin inflation is a heuristic, not a coverage theorem"`
- `"coverage": 0.9090909090909091`, `"fixed_window_coverage": 0.9119318181818182`, `"mean_width": 0.425124999999998`, `"fixed_window_mean_width": 0.42279427695213395`
- `"name": "owned_pytest"`, `"name": "cold_replay"`, `"name": "row_lint"`, `"exit_code": 0`, `"percent": 100.0`
- `"gate_policy": "current_milestone_only_v1"`, `"affects_gate": false`, `"repository_python_suite_nonzero_exit"`, `"timed_out": true`

## RECOMMENDATION
KEEP

## experiment_9776_v826_halueval_logits_a.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a logit-collection and determinism receipt artifact for HaluEval shard A making no comparative or efficacy claim: there are no comparator arms, no generated outputs, no training, and no label access. For its narrower operational role as a collection-integrity receipt, integrity would be refuted by failed or incomplete forward calls, non-zero logit drift on end-of-shard repeats, opened label files, a non-null measurement error, or non-completed statuses among the 297 elided per-unit rows (which, along with the external feature table and raw-pair archive contents, are not included in this truncated JSON).

## WAS THAT CHECKED
Yes, for collection integrity and determinism within the visible receipt: `current_work_receipts` records all 610 planned forward calls completed with 0 failures (600 collection forwards plus 10 spot-check forwards), `spot_check_rows` checks 5 end-of-shard repeats (`selection_order` 0, 60, 120, 180, 240) and finds `0.0` max absolute logit error with `passed: true`, `preconditions_checked` and `label_access_count` confirm no labels were opened, and `measurement_error` is `null`. Non-gating repository health tests timed out (`health_run`), though `affects_gate` is `false`. No efficacy evaluation, ground-truth scoring, or baseline comparison was performed, and 297 of 300 unit rows are elided.

## EVIDENCE
- `"honest_verdict": "complete_null_v826_halueval_logits_a"`
- `"verdict_class": "null"`
- `"methodology"`: `"Readiness describes collection integrity; no efficacy claim."`
- `"logits_a_ready_score": 0`
- `"label_access_count": 0`
- `"label_files_unopened": true`
- `"generated_tokens": 0`
- `"inference_substrate_class": "model_load_no_generation"`
- `"small_ebm_training"` / `"performed": false`
- `"item_count": 300`, `"forward_count": 600`, `"spot_check_forward_count": 10`
- `"forward_calls_completed": 610`, `"forward_calls_failed": 0`
- `"spot_check_max_abs_logit_error": 0.0`
- `"measurement_error": null`
- `"verifier_is_oracle": false`

## RECOMMENDATION
KEEP

## experiment_9777_v826_halueval_logits_b.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a data-collection and readiness receipt artifact for HaluEval Shard B logits (`exp9777-halueval-logits-b`), making no comparative, modeling, or efficacy claim (`Readiness describes collection integrity; no efficacy claim.`). It opens no label files and evaluates no baselines or detectors. To the extent it attests to operational collection integrity and runtime determinism, that receipt would be refuted by any non-zero `spot_check_max_abs_logit_error` or `passed: false` in `spot_check_rows`, any failed or missing forward pass (`forward_calls_failed > 0` or fewer than 610 completed forwards), any incomplete item row (`status != "completed"`), leaked label access (`label_access_count > 0` or `label_files_unopened: false`), unexpected token generation (`generated_tokens > 0`), missing raw pair archives (`raw_pair_archive_count != 30`), or a failing milestone gate check. No efficacy or baseline comparison is present because none is claimed.

## WAS THAT CHECKED
Yes, for collection integrity and determinism: `current_work_receipts` records 1 completed model load and 610/610 completed forward calls (600 collection + 10 spot-check forwards) with 0 failures and 0 generated tokens; `spot_check_rows` checks 5 end-of-shard repeats (`selection_order` 0, 60, 120, 180, 240) and reports `max_abs_logit_error` of `0.0` with `passed: true` on all five; `preconditions_checked` and `label_access_count` confirm zero label access; `rows` / `per_unit_rows` cover 300 items (3 shown, 297 elided); and `gate_check_summary` shows `owned_pytest`, `ruff`, and `format` passing (7 additional checks elided). Repo-wide `health_run` checks (`e2e_018_021` and `repository_health`) timed out, but are marked `affects_gate: false` under `current_milestone_only_v1`. No comparative or efficacy checks were run, as the artifact makes no efficacy claim; downstream aggregators reading `honest_verdict` / `verdict_class` simply should not treat this readiness receipt as a scientific efficacy win.

## EVIDENCE
- `methodology`: `"Live frozen GPU1 Qwen3.8-27B full-vocabulary dual-pass logits; literal sealed conditional query/response and unconditional Assistant response newline templates; right pad512, memory_clear before every forward, zero generation and label access; exact Exp9763 float64 vectors; every tenth item archived; five end-of-shard repeats. Readiness describes collection integrity; no efficacy claim."`
- `honest_verdict`: `"complete_positive_v826_halueval_logits_b"`
- `verdict_class`: `"positive"`
- `logits_b_ready_score`: `1`
- `label_access_count`: `0`
- `label_files_unopened`: `true`
- `generated_tokens`: `0`
- `item_count`: `300`
- `forward_count`: `600`
- `spot_check_forward_count`: `10`
- `forward_calls_attempted`: `610`
- `forward_calls_completed`: `610`
- `forward_calls_failed`: `0`
- `spot_check_max_abs_logit_error`: `0.0`
- `raw_pair_archive_count`: `30`
- `measurement_error`: `null`
- `verifier_is_oracle`: `false`
- `gate_policy`: `"current_milestone_only_v1"`
- `affects_gate`: `false`

## RECOMMENDATION
KEEP

## experiment_9778_v826_halueval_logits_c.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a blind logit-collection and readiness receipt artifact rather than a comparative or efficacy study (no labels are opened, no model or method is evaluated against ground truth, and no baseline or rival arm is compared). The only operational integrity assertions it records—complete 300-item / 600-forward dual-pass logit collection on live GPU1, zero token generation, zero label access, and bit-exact repeat determinism across 5 end-of-shard spot checks—would be refuted by failed or missing forward calls, incomplete row statuses, non-zero token generation or label access, a non-null measurement error, or any non-zero `max_abs_logit_error` on the repeat spot checks. Note that the artifact also lacks any downstream label scoring or comparator arms (by design, as labels remain unopened), and only 3 of 300 `rows` are shown in the truncated JSON while the remaining 297 are elided.

## WAS THAT CHECKED
Yes, for operational collection integrity, and not applicable for comparative efficacy because no efficacy claim is made. Collection execution and blinding are checked in `current_work_receipts` (1 model load, 610 completed forwards with 0 failures, 0 generated tokens), `gpu_telemetry` (GPU 1 VRAM usage rising from 4 MB to 16672–16746 MB), `preconditions_checked` (`label_files_unopened` true), `label_access_count` (0), `rows` / `per_unit_rows` (completed status on shown rows), and `spot_check_rows` (5 repeats at selection orders 0, 60, 120, 180, and 240, all passing with 0.0 max absolute logit error). Repository-wide `health_run` tests (`e2e_018_021` and `repository_health`) timed out, but are marked non-gating (`affects_gate` false) and do not bear on logit collection integrity; `gate_check_summary` entries shown (`owned_pytest`, `ruff`, `format`) passed with 100.0% owned statement coverage.

## EVIDENCE
- `methodology` explicitly states `Readiness describes collection integrity; no efficacy claim.`
- `logits_c_ready_score` is `1`, `honest_verdict` is `complete_positive_v826_halueval_logits_c`, and `verdict_class` is `positive`
- `label_access_count` is `0`, `label_files_unopened` is `true`, `generated_tokens` is `0`, `verifier_is_oracle` is `false`, and `small_ebm_training` has `performed` set to `false`
- `item_count` is `300`, `forward_count` is `600`, `spot_check_forward_count` is `10`, `raw_pair_archive_count` is `30`, and `measurement_error` is `null`
- `current_work_receipts` records `model_invoked` as `true`, `model_loads_completed` as `1`, `forward_calls_completed` as `610`, `forward_calls_failed` as `0`, and `inference_substrate_class` as `model_load_no_generation`
- `spot_check_max_abs_logit_error` is `0.0`, and all five entries in `spot_check_rows` have `max_abs_logit_error` of `0.0` and `passed` of `true`
- `rows` and `per_unit_rows` record `status` as `completed` and `absolute_metric` as `1.0`, while outputting archived artifacts at `shard_feature_table_reference`, `raw_pair_manifest_reference`, `runtime_reference`, and `work_reference`
- `health_run` records `affects_gate` as `false` with `timeouts` for `e2e_018_021` and `repository_health`

## RECOMMENDATION
KEEP

## experiment_9779_halueval_admission.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a pre-gate failure receipt (`blocked_gate_check_v1`) for an experiment that never executed, so it makes no scientific or comparative claim. Its sole operational assertion—that Exp9779 was blocked at pre-gate because 1 of 4 upstream gates failed—would be refuted if `gates_evaluated` showed all four gates passing or disagreed with the top-level failure fields.

## WAS THAT CHECKED
Yes, directly in `gates_evaluated`, `blocked_diagnostic_contract`, and `gate_check_summary`. All sections consistently record `exp9776-halueval-logits-a.logits_a_ready_score` failing (`actual` 0 vs `expected` 1) while the other three upstream gates passed, resulting in `status` `"blocked"` and `duration_s` `0.0`. No experimental execution, admission, or comparison took place.

## EVIDENCE
- `"schema": "blocked_gate_check_v1"`
- `"status": "blocked"`
- `"duration_s": 0.0`
- `"honest_verdict": "blocked_gate_check_failed"`
- `"blocked_at_layer": "conductor_pre_gate"`
- `"gate_check_summary": "gate-unsat(final): 1 of 4 gate(s) failed; first failure: exp9776-halueval-logits-a.logits_a_ready_score (actual=0 == expected=1)"`
- `"upstream": "exp9776-halueval-logits-a"`
- `"artifact_field": "logits_a_ready_score"`
- `"expected": 1`
- `"actual": 0`
- `"passed": false`

## RECOMMENDATION
KEEP

## experiment_9784_v826_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
There is no comparative, causal, or scientific efficacy claim in this artifact to refute: it is a synthesis-only administrative reconciliation receipt that loads no models, runs no inference, evaluates no method against a baseline, and explicitly marks scientific paper readiness as false while preserving upstream nulls and missing experiments (9780–9783). Treating only its administrative reconciliation receipt as a checkable statement, it would be falsified by failed input authentication, failed owned-code validation gates (owned tests, lint, preexisting importers, or coverage), or misrepresenting missing/null upstream slots as scientific successes.

## WAS THAT CHECKED
No comparative or scientific claim was tested because none is made (no model evaluation, no rival baseline, no held-out inference, and zero effective independent groups; four upstream slots 9780–9783 are missing, and 9 of 12 outcome rows plus 7 of 10 gate checks are elided in this excerpt). For the administrative receipt itself, yes: input authentication (`preconditions_checked`), owned-code tests/lint/importer checks (`gate_check_summary`), 100% owned statement coverage (`owned_statement_coverage`), and historical FoVer publication gates (`publication_gates`) were run and passed, while the non-gating `health_run` suites (`historical_e2e` and `repository_health`) timed out and were recorded as failed with `affects_gate` set to false.

## EVIDENCE
- `"claim_scope": "Administrative reconciliation only; upstream nulls, blocks and missing measurements remain unchanged."`
- `"task_classification": "synthesis_only"`
- `"honest_verdict": "complete_positive_v826_reconciliation"`
- `"verdict_class": "positive"`
- `"reconciliation_ready_score": 1`
- `"inference_substrate_class": "no_model_load"`
- `"MODEL_SPECS": []`
- `"generated_tokens": 0`
- `"operation": "authenticate_and_reconcile_eleven_upstream_slots"`
- `"forward_calls": 0`
- `"model_loads": 0`
- `"current_science_paper_ready": false`
- `"independent_generalization_score": null`
- `"service_cost_ready_score": null`
- `"effective_independent_groups": 0`
- `"unit": "administrative outcome slots"`
- `"authenticated_inputs": true`
- `"inference_required": false`
- `"gate_scope": "current_owned_code_only"`
- `"current_measurement": false`
- `"disposition": "missing"`
- `"disposition": "null"`
- `"arena_strength_established": false`
- `"scientific_success_inferred": false`
- `"affects_gate": false`
- `"timed_out": true`

## RECOMMENDATION
KEEP
