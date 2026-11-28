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
| CLAIM_REFUTED_BY_OWN_DATA | 1 |
| NO_CLAIM | 6 |

## experiment_9314_v792_victris_td_calibration_replay.json

**CLAIM_REFUTED_BY_OWN_DATA**

## VERDICT
CLAIM_REFUTED_BY_OWN_DATA

## THE HEADLINE CLAIM
While honestly reporting zero simulator matches (`no_arena_sim`), the artifact claims offline method qualification (`victris_td_calibration_qualified`, `required_checks_passed: true`) across its six acceptance gates—specifically including that its corrupted-feedback ACI conformal filter bounds miscoverage across `epsilon in [0.0, 0.05, 0.10]` below the unfiltered baseline, alongside TD(lambda) Brier reduction, replay coverage retention, 5-generation Bradley-Terry ordering, replay auditing, and sub-5ms standalone bundle parity.

## WHAT WOULD REFUTE IT
1. The corrupted-feedback ACI filter failing to achieve lower miscoverage than the unfiltered baseline across `corruption_epsilon` in `[0.0, 0.05, 0.10]` (e.g., tying `unfiltered_miscoverage` on every row) or failing to bound miscoverage at `alpha_target`.
2. In TD(lambda) calibration, `calibrated_brier` failing to beat `initial_brier` on held-out out-of-sample trajectories, or `coverage_with_replay` falling short of the target `1 - alpha_target` coverage (the artifact lacks an in-sample vs. out-of-sample split indicator and an `alpha_target` field on `td_calibration_rows`).
3. In Bradley-Terry ranking, non-monotonic or statistically indistinguishable generation ratings (adjacent `bt_ci95` intervals overlap, and the artifact lacks any simulator match outcomes).

## WAS THAT CHECKED
Yes for the corrupted-feedback ACI filter—and the artifact's own rows directly refute the claim. In `corrupted_feedback_rows`, `filtered_miscoverage` is compared against `unfiltered_miscoverage` at `corruption_epsilon` values `0.0`, `0.05`, and `0.1`: on all three rows, `filtered_miscoverage` is identically equal to `unfiltered_miscoverage` (`0.145833 == 0.145833`, `0.041667 == 0.041667`, `0.0 == 0.0`), never falling below the unfiltered baseline. In addition, at `corruption_epsilon = 0.0`, `filtered_miscoverage` (`0.145833`) exceeds `alpha_target` (`0.1`), and as corruption increases (`0.0 -> 0.05 -> 0.1`), `unfiltered_miscoverage` paradoxically drops to `0.0`, showing the test never even degraded the unfiltered baseline under corruption.

For TD(lambda) calibration and replay coverage, `td_calibration_rows` checks `calibrated_brier < initial_brier` and `coverage_with_replay > coverage_without_replay`, but the artifact lacks any verification that `calibrated_brier` was scored out-of-sample rather than in-sample and lacks `alpha_target` on `td_calibration_rows` (where `coverage_with_replay = 0.777778` sits below `1 - alpha_target` for all three `alpha_target` levels in `adaptation_round_rows`: `0.95`, `0.90`, `0.85`). For replay integrity, bundle parity, and latency, `replay_audit_rows`, `standalone_bundle_reference`, and `tick_latency_rows` check those mechanical properties on synthetic fixtures, and the absence of `arena_sim` matches is honestly disclosed.

## EVIDENCE
- `"honest_verdict": "complete_null_victris_td_calibration_qualified_no_arena_sim"`
- `"required_checks_passed": true`
- `"corrupted_feedback_aci_stability"`
- `"condition": "Corrupted-feedback ACI filter bounds miscoverage across epsilon in [0.0, 0.05, 0.10] below unfiltered baseline"`
- `"corrupted-feedback robust ACI conformal filter, deterministic official-format replay integrity verifier, 5-generation Bradley-Terry tournament ranker, and standalone zero-LLM bot bundle parity below 5ms per tick"`
- `"corrupted_feedback_rows"` row 0: `"alpha_target": 0.1`, `"corruption_epsilon": 0.0`, `"filtered_miscoverage": 0.145833`, `"unfiltered_miscoverage": 0.145833`, `"safe_reposition_fraction": 0.104167`
- `"corrupted_feedback_rows"` row 1: `"alpha_target": 0.1`, `"corruption_epsilon": 0.05`, `"filtered_miscoverage": 0.041667`, `"unfiltered_miscoverage": 0.041667`, `"safe_reposition_fraction": 0.1875`
- `"corrupted_feedback_rows"` row 2: `"alpha_target": 0.1`, `"corruption_epsilon": 0.1`, `"filtered_miscoverage": 0.0`, `"unfiltered_miscoverage": 0.0`, `"safe_reposition_fraction": 0.270833`
- `"td_calibration_rows"`: `"coverage_with_replay": 0.777778`, `"coverage_without_replay": 0.111111`, `"coverage_without_replay": 0.041667`
- `"adaptation_round_rows"`: `"alpha_target": 0.05`, `"alpha_target": 0.1`, `"alpha_target": 0.15`

## RECOMMENDATION
CORRECT_THE_RECORD

## experiment_9325_v793_contract.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is an infrastructure contract-binding and receipt-replay scaffolding artifact (`honest_verdict = "complete_null_v793_contract"`) that runs no model inference, makes no comparative method claim, and explicitly disclaims any scientific benefit or generalization. There is no comparative scientific hypothesis to refute; only an administrative inconsistency—such as a failed consumer test shard (`passed: false` or nonzero `exit_code`), a mismatched SHA-256 input check in `gate_check_summary`, task-count mismatch (`completed_count` != `attempted_count` or `failed_count` > 0), or an unauthorized promotion flag (`activation_authorized`, `current_science_paper_ready`, or `external_publication_authorized` set to `true`)—would contradict its administrative readiness status.

## WAS THAT CHECKED
Yes, for administrative binding and gating within the visible portion of the artifact: `gate_check_summary` checks SHA-256 equality on contract inputs (3 entries shown passing; 1,945 elided), `consumer_shard_rows` records pytest shard execution (3 entries shown with `passed: true` and `exit_code: 0`; 13 elided), task counts show 14 attempted, 14 completed, and 0 failed/censored/excluded, and all scientific/publication/activation authorization flags are `false`. Because the provided excerpt elides most `gate_check_summary` and `consumer_shard_rows` entries and truncates before fields alphabetically after `historical_model_provenance` (including `honest_verdict`, `replay_authority_ready_score`, `required_checks_passed`, `rows`, and `validation_receipts`), those omitted administrative entries cannot be inspected directly here, though no comparative or scientific claim is being made.

## EVIDENCE
- `"track": "infrastructure"`
- `"inference_substrate_class": "no_model_load"`
- `"MODEL_SPECS": []`
- `"current_llm_invocations": 0`
- `"generated_tokens": 0`
- `"effective_independent_groups": 0`
- `"independent_generalization_score": 0`
- `"scope": "Administrative contract and original methods only; no measured human benefit or ARC solve. Cannot close GAP-ORACLE-DISTINCT or GAP-DETECTOR-AUROC-4208."`
- `"allowed_claims"` contains `"administrative task binding"`, `"authenticated original human and method authority"`, and `"frozen secondary label sensitivity protocol"`
- `"condition": "unmeasured; fixtures and historical receipts grant no independent benefit"`
- `"activation_authorized": false`
- `"current_science_paper_ready": false`
- `"external_publication_authorized": false`
- `"contract_ready_score": 1`
- `"contract_ready_score": "Exact task equality is independent of scientific availability."`
- `"attempted_count": 14`, `"completed_count": 14`, `"failed_count": 0`, `"censored_count": 0`, `"excluded_count": 0`

## RECOMMENDATION
KEEP

## experiment_9326_v793_validation_remediation.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a validation-infrastructure remediation and readiness-gate receipt artifact making no comparative, model, or scientific generalization claim, and its own terminal status is disqualified (`0` readiness score, required checks failed). If read purely as an operational disqualification receipt, it would be refuted only if every conjunctive acceptance gate had actually passed (all 17 remediated shards passing with zero failed nodes, all 24 validation checks passing, and zero post-fix failures across all five defect buckets). No comparator arm, model evaluation, or held-out generalization test is present or claimed, and 14 shard summary rows, 19 `rows` entries, and 20 `gate_check_summary` entries are elided in this artifact excerpt.

## WAS THAT CHECKED
Yes, for the operational readiness gates: the artifact ran fresh subprocess shard checks (12 of 17 passed), validation and coverage checks (18 of 24 passed, with 21 missing statements in modified-statement coverage), and five defect-bucket checks, and honestly emitted a disqualified verdict (`shard_remediation_ready_score` = 0, `required_checks_passed` = false). One internal sub-gate tension is present: `acceptance_gates.five_defect_controls` reports `passed: true` ("All five Exp9271 defect reproduction controls and fixes pass") even though `defect_4_substrate_precedence_and_v784_cli` records `passed: false` and `after_failures: 1` (while `negative_control_observed: true` and `remediated_passed: true`, and `completed_count` = 17 / `failed_count` = 5 out of 22 counts only the 5 failing shards as failed). That sub-gate discrepancy does not contradict or overturn the already-disqualified headline verdict, which fails on `remediated_shards` and `owned_validation_and_coverage`. Comparative model/baseline checks were not run because no model load or scientific comparison was requested.

## EVIDENCE
- `"honest_verdict": "complete_disqualified_v793_validation_remediation"`
- `"verdict_class": "disqualified"`
- `"shard_remediation_ready_score": 0`
- `"required_checks_passed": false`
- `"scope": "Validation infrastructure remediation only; no model load, LLM generation, or independent scientific generalization claim."`
- `"MODEL_SPECS": []`
- `"inference_substrate": "cpu_deterministic_validation_remediation"`
- `"inference_substrate_class": "no_model_load"`
- `"model_invocation_status": "not_requested"`
- `"effective_independent_groups": 0`
- `"independent_generalization_score": 0`
- `"attempted_count": 22`, `"completed_count": 17`, `"failed_count": 5`
- `"remediated_shard_rows"` reports `"passed_count": 12` and `"shard_count": 17`, with `"remediated_shards"` having `"passed": false`
- `"validation_receipts"` reports `"check_count": 24`, `"passed_count": 18`, `"missing_statements": 21`, `"statement_percent": 87.27272727272727`, with `"owned_validation_and_coverage"` having `"passed": false`
- `"five_defect_controls"` reports `"condition": "All five Exp9271 defect reproduction controls and fixes pass"` and `"passed": true`, while `"defect_id": "defect_4_substrate_precedence_and_v784_cli"` reports `"before_failures": 2`, `"after_failures": 1`, `"negative_control_observed": true`, `"remediated_passed": true`, and `"passed": false`

## RECOMMENDATION
KEEP

## experiment_9327_forward_qualification.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a pre-gate receipt artifact recording that experiment 9327 was never executed; it makes no experimental, methodological, or comparative claim. The only operational assertion it records—that execution was blocked at the conductor pre-gate because the upstream gate failed—would be refuted if `gates_evaluated` showed `passed: true` or `actual: 1`, or if the referenced upstream file `experiment_9326_v793_validation_remediation.json` actually contained `shard_remediation_ready_score` equal to `1`.

## WAS THAT CHECKED
Yes for internal consistency: `gates_evaluated` contains 1 entry (`passed: false`, `actual: 0`, `expected: 1`, `op: "=="`), which matches `gate_check_summary`, `blocked_diagnostic_contract`, `status`, and `honest_verdict`. No experiment ran (`duration_s: 0.0`), so no experimental hypothesis, oracle, model generalization, or baseline comparison was executed or checked. Independent inspection of the upstream artifact at `failed_evidence_path` is not present in this artifact.

## EVIDENCE
- `"schema": "blocked_gate_check_v1"`
- `"status": "blocked"`
- `"duration_s": 0.0`
- `"honest_verdict": "blocked_gate_check_failed"`
- `"blocked_at_layer": "conductor_pre_gate"`
- `"gate_check_summary": "gate-unsat(final): 1 of 1 gate(s) failed; first failure: exp9326-validation-remediation.shard_remediation_ready_score (actual=0 == expected=1)"`
- `"upstream": "exp9326-validation-remediation"`
- `"artifact_field": "shard_remediation_ready_score"`
- `"op": "=="`
- `"expected": 1`
- `"actual": 0`
- `"passed": false`

## RECOMMENDATION
KEEP

## experiment_9493_v805_contract.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is an infrastructure scaffolding, contract-binding, and receipt-replay artifact that makes no comparative or scientific claim, and even disqualifies its own administrative contract readiness (`honest_verdict = "complete_disqualified_v805_contract"`, `contract_ready_score: 0`). Because no comparative claim is made, there is no scientific claim to refute; the only thing that could contradict this administrative record would be evidence that it covertly claimed scientific benefit, generalization, or contract readiness despite zero model runs and disqualified gates, or that the unshown trailing gate/receipt rows contradicted its disqualified status. Note that the artifact excerpt lacks the trailing fields after `historical_model_provenance` (such as `rows`, `validation_receipts`, `required_checks_passed`, `replay_authority_ready_score`, and the in-file `honest_verdict` field) as well as elided entries in `consumer_shard_rows`, `gate_check_summary`, and `full_task_objects`.

## WAS THAT CHECKED
No comparative method evaluation was run or claimed: no models were loaded or invoked, zero tokens were generated, and zero independent scientific groups were evaluated. Within the visible administrative fields, no scientific benefit or readiness claim appears; `gate_check_summary` (3 of 2,075 entries shown) and `consumer_shard_rows` (3 of 17 entries shown) record passing administrative checks, while the specific failing check(s) responsible for `contract_ready_score: 0` and the disqualified verdict are absent from the truncated excerpt.

## EVIDENCE
- `claim_scope` / `scope`: `"Administrative contract and original methods only; no measured human benefit or ARC solve. Cannot close GAP-ORACLE-DISTINCT or GAP-DETECTOR-AUROC-4208."`
- `allowed_claims`: `"administrative task binding"`, `"authenticated original human and method authority"`, `"frozen secondary label sensitivity protocol"`
- `acceptance_gates` / `scientific_benefit` / `condition`: `"unmeasured; fixtures and historical receipts grant no independent benefit"`
- `field_principles`: `"Immutable operands and executed checks bind this administrative field; no scientific benefit is inferred."`
- `track`: `"infrastructure"`
- `inference_substrate_class`: `"no_model_load"`
- `MODEL_SPECS`: `[]`
- `current_llm_invocations`: `0`
- `generated_tokens`: `0`
- `effective_independent_groups`: `0`
- `independent_generalization_score`: `0`
- `exposure_scope`: `"exposed_development"`
- `contract_ready_score`: `0`
- `activation_authorized`: `false`
- `current_science_paper_ready`: `false`
- `external_publication_authorized`: `false`

## RECOMMENDATION
KEEP

## experiment_9496_v805_victris_cfr_opponent_search.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
Because the `arena_sim` simulator is unavailable, the experiment reports an honest null for real simulator performance and generalization (`complete_null_victris_cfr_search_qualified_no_arena_sim`, `scientific_effect_measured: false`, `independent_generalization_score: 0`) while claiming only offline method qualification on a synthetic tactical fixture (CFR+ exploitability reduction, adaptive opponent-mixture regret below a fixed prior, 6-generation synthetic replay/BT/Conformal Elo audit, shout isolation and split enforcement, sub-5ms standalone zero-LLM bundle parity, and 100% owned statement coverage).

## WHAT WOULD REFUTE IT
- **Honest-null / non-fabrication claim:** Any non-null real-match win rate, `heldout_matches_played > 0`, `scientific_effect_measured: true`, `independent_generalization_score > 0`, or a positive verdict token despite `arena_sim_installed: false` and the missing `arena_sim-0.83.0.whl` wheel.
- **Offline qualification gates:** Any `(depth, iterations)` entry in `cfr_convergence_rows` where `final_exploitability >= initial_exploitability` or `certificate_acceptance_rate < 1.0`; any regime in `opponent_shift_rows` with `adaptive_mixture_regret >= fixed_prior_regret`, lost replay coverage, or `shout_ignored: false`; any generation in `replay_audit_rows` failing `deterministic_match`, `tamper_rejected`, or monotonic Bradley-Terry / Conformal Elo ordering; any bundle/candidate exceeding `5.0` ms per tick or failing `roundtrip_exact_match` / `zero_llm_calls`; or any failing validation check or incomplete owned statement coverage.
- **What the artifact lacks (outside its claimed scope):** An installed `arena_sim` simulator wheel to execute the 200 censored held-out matches (`100` held-out seeds across `2` opponents) and evaluate real gameplay generalization against non-trivial arena opponents rather than synthetic fixtures and a `fixed_prior_regret` baseline.

## WAS THAT CHECKED
Yes, for every part of the bounded honest-null and offline-qualification claim:
- **Simulator absence and censoring:** Checked in `preconditions_checked` (`arena_sim_simulator` reports `available: false` and `missing_file`), `heldout_summary` (`n: 0`, `win_rate: null` for both `ts-starter` and `random`), `archive_versions` (`dev_win_rate: null` for all 6 versions), `rows` (`censor_reason: "arena_sim_wheel_missing"`), and `sample_size_budget` (`censored: 200`).
- **CFR+ exploitability reduction and safety certificates:** Checked across all 6 `(depth, iterations)` cells in `cfr_convergence_rows` (`d` in `[1, 2]`, `T` in `[4, 8, 16]`) and per-fixture `rows`; exploitability decreases monotonically with `T` and `d`, with `certificate_acceptance_rate: 1.0` and non-zero `sequential_equilibrium_tie_breaks` exercised at `T = 8`.
- **Non-stationary opponent-mixture adaptation and shout isolation:** Checked across 3 switch regimes (`aggressive_rush`, `kiting_ranged`, `zone_control_trap`) in `opponent_shift_rows` (`adaptive_mixture_regret` strictly below `fixed_prior_regret: 0.24`, non-zero `cpc_lr_clamp_rate`, `coverage_with_replay: 1.0`, `shout_ignored: true`) and in `site_rules_checks` (`dev_heldout_disjoint: true`, `opponent_shout_ignored: true`).
- **6-generation replay audit and bundle parity:** Checked in `replay_audit_rows` (monotonic Bradley-Terry and Conformal Elo progression across `v1_exp9258`..`v6_exp9496`, `deterministic_match: true`, `tamper_rejected: true`), `standalone_bundle_reference` (`roundtrip_exact_match: true`, `zero_llm_calls: true`, `max_tick_ms: 1.5148`), and `tick_latency_rows` (all `max_ms <= 1.5587`, `within_5ms_target: true`).
- **Owned tests and coverage:** Checked in `validation_receipts` and `owned_statement_coverage` (`percent: 100.0`, `complete: true`, `required_checks_passed: true`).
- **Not checked (explicitly disclaimed):** Real `arena_sim` gameplay win rates, out-of-sample generalization, and strong live-simulator rivals were not tested because `arena_sim` is missing; the 6-generation Elo audit and `pairwise_accuracy: 1.0` ensemble metrics reflect synthetic fixture evaluation only, which matches the artifact's null verdict and `exposure_scope`.

## EVIDENCE
- `honest_verdict`: `"complete_null_victris_cfr_search_qualified_no_arena_sim"`
- `scientific_effect_measured`: `false`, `independent_generalization_score`: `0`, `arena_sim_installed`: `false`, `heldout_matches_played`: `0`
- `claim_scope`: `exposure_scope`: `"synthetic_tactical_fixture_not_arena_sim"`, `"honest method qualification on synthetic_tactical_fixture_not_arena_sim with zero fabricated simulator matches"`
- `preconditions_checked`: `"arena_sim_simulator"`, `available`: `false`, `"missing_module"`, `"missing_file"`
- `heldout_summary`: `"ts-starter"` and `"random"` both have `n`: `0`, `win_rate`: `null`; `sample_size_budget`: `censored`: `200`; `rows`: `censor_reason`: `"arena_sim_wheel_missing"`
- `cfr_convergence_rows`: `initial_exploitability`: `0.059662` -> `final_exploitability`: `0.035846`, `0.022143`, `0.009532` (depth `1`); `initial_exploitability`: `0.031286` -> `final_exploitability`: `0.019918`, `0.012856`, `0.005534` (depth `2`); `certificate_acceptance_rate`: `1.0`
- `opponent_shift_rows`: `adaptive_mixture_regret`: `0.192524`, `0.226831`, `0.233679` vs `fixed_prior_regret`: `0.24`; `coverage_with_replay`: `1.0`; `shout_ignored`: `true`
- `replay_audit_rows`: `bradley_terry_rating`: `878.1794`, `1177.5311`, `1410.8023`, `1549.5139`, `1845.621`, `2138.3523`; `deterministic_match`: `true`; `tamper_rejected`: `true`
- `standalone_bundle_reference`: `roundtrip_exact_match`: `true`, `zero_llm_calls`: `true`, `max_tick_ms`: `1.5148`; `tick_latency_rows`: `within_5ms_target`: `true`
- `site_rules_checks`: `dev_heldout_disjoint`: `true`, `opponent_shout_ignored`: `true`
- `owned_statement_coverage`: `complete`: `true`, `percent`: `100.0`; `required_checks_passed`: `true`

## RECOMMENDATION
KEEP

## experiment_9506_v805_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This artifact is a blocked-gate capstone accounting receipt aggregating upstream administrative outcomes rather than making a comparative scientific or performance claim. What would contradict its receipt status is asserting a positive scientific outcome or authorizing activation despite failed upstream gates, zero evaluated scientific predictions, and missing simulation dependencies. Any future comparative claim on these branches would require evaluating actual frozen scientific predictions (currently absent), a CES reference file (currently missing), live ARC environment execution, and real simulator matches with the missing `arena_sim-0.83.0.whl` wheel against their stated baselines (`mean_entropy`, `max_entropy`, `probability_length_error_probability`, or live arena opponents).

## WAS THAT CHECKED
Yes, at the administrative/accounting level. The artifact records the failed and blocked gates across `continuation_decisions` (Exp9493 8-shard contract disqualification, Exp9494 pre-gate refusal, Exp9495 upstream-retired skip, and terminal-blocked scientific collection), `confirmed_branch_results` (Exp9496 failing `arena_sim_module_import` and `arena_sim_wheel_sha256` with `missing_file`), `collection_partition` (zero attempted scientific answers), `arc_summary` (disqualified offline deterministic controls with `value_added: false`), and `ces_summary` / `ca_ocrc_summary` / `conformal_risk_summary` (all comparative branches `unmeasured` or `blocked` with denominator `0`). Correspondingly, the mechanical pre-pass records `honest_verdict = "complete_blocked_declared_gate"` and `inference_substrate = "aggregation_from_upstream_artifacts"`, and the artifact withholds activation. Comparative scientific hypotheses were not checked because the artifact lacks frozen scientific predictions, the CES reference file, live ARC solve trajectories, and the `arena_sim` wheel.

## EVIDENCE
- `"MODEL_SPECS": []`
- `"activation_authorized": false`
- `"principle": "Frozen conditions establish accounting only; secondary evidence never rescues primary science"`
- `"attempted_scientific_answers": 0`
- `"execution_deficit_answers": 900`
- `"execution_only": true`
- `"independent_generalization_score": 0`
- `"secondary_signal_score": 0`
- `"primary_gate_rescue": false`
- `"status": "unmeasured"`
- `"status": "blocked"`
- `"censor_reason": "missing_frozen_scientific_predictions"`
- `"censor_reason": "missing_reference_and_scientific_predictions"`
- `"verdict_class": "disqualified"`
- `"scope": "Offline deterministic method controls; no independent solve evidence"`
- `"value_added": false`
- `"honest_verdict": "complete_null_victris_cfr_search_qualified_no_arena_sim"`
- `"observed": "missing_file"`
- `"disposition": "terminal_blocked"`

## RECOMMENDATION
KEEP

## experiment_9494_validation_closure.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a pre-gate failure receipt recording that Exp9494 never executed; it makes no experimental or comparative claim. Its factual block record would only be contradicted if the entries in `gates_evaluated` showed `passed` as true (or `actual` equal to `expected`), if `honest_verdict` reported a positive outcome despite `status` being blocked and `duration_s` being 0.0, or if the referenced upstream artifact actually held `1` for `contract_ready_score` and `replay_authority_ready_score` (which cannot be verified without the upstream file itself).

## WAS THAT CHECKED
Yes for internal receipt consistency: both entries in `gates_evaluated` record `actual` = 0 (`int`) against `expected` = 1 (`int`) with `passed` = false, matching `gate_check_summary`, `blocked_diagnostic_contract`, `status`, and `honest_verdict`. No experimental methods, baselines, or validation-defect closures named in `title` were evaluated because the run halted at `conductor_pre_gate` before execution; the upstream file itself is not embedded in this artifact.

## EVIDENCE
- `schema`: `blocked_gate_check_v1`
- `status`: `blocked`
- `duration_s`: `0.0`
- `honest_verdict`: `blocked_gate_check_failed`
- `blocked_at_layer`: `conductor_pre_gate`
- `gate_check_summary`: `gate-unsat(final): 2 of 2 gate(s) failed; first failure: exp9493-contract.contract_ready_score (actual=0 == expected=1)`
- `gates_evaluated` entries: `artifact_field` `contract_ready_score` and `replay_authority_ready_score`, both with `op` `==`, `expected` `1`, `actual` `0`, `actual_type` `int`, and `passed` `false`

## RECOMMENDATION
KEEP
