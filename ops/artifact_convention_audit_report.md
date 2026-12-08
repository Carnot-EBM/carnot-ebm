# Artifact convention audit

Can a stranger CHECK each artifact's claim, or must they trust it? Two conventions:
a comparative claim records PER-UNIT ROWS; a blocked verdict records WHY.

This audit never edits an artifact and never blocks anything. It surfaces; the operator
decides. Verdicts downgraded to CANNOT_DETERMINE by the audit-integrity guard rest on
evidence the reviewer could not have read -- do NOT act on them.

| verdict | count |
|---|---|
| CHECKABLE | 5 |
| CANNOT_DETERMINE | 3 |

## experiment_9962_v840_mmlupro_rust_parity.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
A zero-unsafe native Rust float64 reimplementation achieves full decision parity (`decision_agreement_rate` = 1.0) and float64 machine-precision probability parity (`max_abs_prob_diff_all_heads` = 8.881784197001252e-16) with the frozen Python reference across 900 admitted MMLU-Pro items and all 21 heads (`honest_verdict` = `complete_positive_v840_mmlupro_rust_parity`), explicitly making no comparative efficacy, exchangeability, target certificate, or gating speedup claim.

## WHAT IS MISSING
nothing (inspected `honest_verdict`, `verdict_class`, `methodology`, `head_count`, `item_count`, `decision_agreement_rate`, `max_abs_prob_diff_all_heads`, `parity_breakdown` covering all 21 heads across all 3 splits `CAL240`/`TEST300`/`TRAIN360` with per-cell `decision_agreement_rate`, `item_count`, `max_abs_prob_diff`, and `max_abs_dscp_pvalue_diff`, `rows`, `per_unit_rows`, `python_batch_ms`, `rust_batch_ms`, `observed_speedup_ratio`, `unsafe_block_count`, `gate_check_summary`, and `health_run`; because `decision_agreement_rate` = 1.0 and `max_abs_prob_diff` / `max_abs_dscp_pvalue_diff` are worst-case bounds per head and split rather than pooled means, every headline number reconciles directly against the 63 per-cell entries and cannot hide an outlier or failing head/split)

## THE CHECK A READER CANNOT DO
none

## experiment_9963_v840_eleven_benchmark_regime_synthesis.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim can be identified because the artifact is truncated mid-JSON inside `conformal_certification_regime_summary` before any verdict, gate-outcome, or summary claim fields appear.

## WHAT IS MISSING
The artifact contains only five alphabetically ordered top-level keys — `MODEL_SPECS` (`[]`), `aggregation_only` (`true`), `authenticated_audit_references` (11 benchmark audit files), `benchmark_count` (`11`), and `conformal_certification_regime_summary` — and cuts off mid-token (`f`) inside `conformal_certification_regime_summary["grounded short QA/claim"][1].protocol.comparison_methods.score_evalue_cal150.arms.kan_tsl_energy["0.2"].sealed_cal150.deploy`. Because every entry in `conformal_certification_regime_summary` carries `"affects_gate": false`, the truncation omits:
1. Any top-level headline claim, status, verdict, or gate result fields (e.g., `verdict`, `status`, `summary`, `gate_check_summary`) that would appear alphabetically after `conformal_certification_regime_summary`.
2. The remaining 7 of the 11 benchmarks listed in `authenticated_audit_references` (`readme`, `tool`, `nlifever`, `general`, `prmbench`, `gsmplus`, `mmlupro`) and the rest of `fever`, along with whatever primary comparative metrics or per-benchmark/per-unit rows exist in the truncated remainder of the artifact.

## THE CHECK A READER CANNOT DO
Does this artifact make a comparative claim or report a blocked gate, and if so, does the truncated remainder contain the per-benchmark/per-unit rows or `gate_check_summary` diagnostic needed to verify it?

## experiment_9964_v840_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Administrative reconciliation of the V840 capstone slots passed (`honest_verdict`: `complete_positive_v840_reconciliation`, `g1`–`g4`: `true`) with no scientific or comparative efficacy claim inferred (`claim_scope`: "Administrative reconciliation only; no scientific success inferred.", `current_science_paper_ready`: `false`).

## WHAT IS MISSING
nothing (inspected `claim_scope`, `honest_verdict`, `g1`–`g4`, `gate_check_summary`, `current_work_receipts`, `current_science_paper_ready`, `cached_manifest_profile.content_profiles`, `continuation_decisions`, `eleven_benchmark_synthesis_summary`, `mmlupro_cohort_and_shards_summary`, `mmlupro_cost_summary`, `mmlupro_rust_parity_summary`, `mmlupro_science_summary`, `health_run`, and `outcome_rows`; this is a non-blocked administrative receipt/reconciliation artifact with no comparative scientific claim and with per-check, per-file, per-stream, and per-slot rows, even though the pasted excerpt truncates mid-JSON inside `outcome_rows` at `experiment_id` 9958).

## THE CHECK A READER CANNOT DO
none

## experiment_9965_v841_contract.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The visible portion reports `contract_ready_score: 1` with 10/10 passed checks in `gate_check_summary` and a nested `adversarial` verifier reference to `honest_verdict: "complete_disqualified_v841_contract"`, but the artifact's actual top-level headline claim and verdict are cut off by truncation mid-JSON inside `health_run`.

## WHAT IS MISSING
The artifact is alphabetically sorted JSON truncated mid-string at `health_run.receipts[0].stderr_reference.path`, leaving only `MODEL_SPECS`, `cached_manifest_profile`, `compact_table_references`, `contract_ready_score`, `current_work_receipts`, `diagnostic_only`, `diagnostic_v840_exp9961_summary`, `duration_s`, `experiment_id`, `flagged_adversarial`, `full_task_objects`, `gate_check_summary`, `gate_policy`, `gating_checks`, `generated_tokens`, and the start of `health_run`. Missing are all top-level fields alphabetically after `health_run` — including the top-level `honest_verdict` / `verdict`, `status`, `summary`, `results`, `rows` (or per-unit tables), and the rubric/breakdown for `contract_ready_score` and `"complete_disqualified_v841_contract"` — as well as the contents of `compact_table_references` (`authority_tables.json`), which is referenced only by path and SHA-256.

## THE CHECK A READER CANNOT DO
Whether the truncated second half of this artifact makes an unsupported comparative claim or records an undiagnosed blocker/disqualification behind `honest_verdict: "complete_disqualified_v841_contract"`, or instead contains only non-comparative contract scaffolding consistent with `MODEL_SPECS: []`, `generated_tokens: 0`, and `gate_check_summary`.

## experiment_9966_v841_acl_cohort_authority.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
The artifact makes no comparative or efficacy claim (`methodology` states "No inference or efficacy claim" and `cohort_size` is 0), and instead reports that cohort materialization was blocked (`honest_verdict`: `blocked_v841_acl_source_eligibility_mismatch`) because source eligibility yielded 79 official test rows (`observed_eligible_official_test_count`) instead of the required 78.

## WHAT IS MISSING
nothing — the artifact records the failing gate (`gate_check_summary` entry `cohort_admission` with `passed: false`), the explicit diagnostic reason (`blocking_reason`), the observed vs. expected count (`observed_eligible_official_test_count: 79` vs. 78 required), exclusion counts (`excluded_counts`), and all 79 eligible `"source_split": "test"` unit IDs in `per_unit_rows`.

## THE CHECK A READER CANNOT DO
none

## experiment_9967_pad1024_runtime_determinism.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9967 was blocked at `conductor_pre_gate` because 1 of 2 upstream pre-gates failed (`exp9966-acl-cohort-authority.acl_cohort_authority_ready_score` observed `0` vs expected `1`), as recorded across `honest_verdict`, `gate_check_summary`, `blocked_diagnostic_contract`, and `gates_evaluated`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9968_v841_victris_counterfactual_cgm_ebr.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be read because the JSON is truncated mid-number (`0.530769`) inside `conformal_elo_summary.evaluation_traces` before any verdict, gate result, or summary claim appears (only `claim_scope`: `"offline finite-controller qualification; no external arena-strength evidence"` is visible).

## WHAT IS MISSING
The remainder of the JSON document after the truncated 8th entry of `conformal_elo_summary.evaluation_traces`, including the rest of `evaluation_traces` (only 7 complete versions and part of an 8th are present out of the 42 listed in `archive_versions`), any summary statistics or intervals inside `conformal_elo_summary`, and all subsequent top-level fields (such as a `verdict`, `gate_check_summary`, comparative metrics, or blocking diagnostics). Present fields inspected are `MODEL_SPECS`, `archive_versions`, `arena_sim_installed`, `arena_strength_established`, `cgm_arbitration_summary` (`formula`, `scope`, `trace`), `claim_scope`, and the truncated `conformal_elo_summary` (`assumption`, `calibration_n`, `calibration_seed`, `calibration_traces`, `evaluation_n`, `evaluation_seed`, `evaluation_traces`).

## THE CHECK A READER CANNOT DO
What headline verdict, comparative qualification claim, or blocking status (along with any gate diagnostics or remaining per-version evaluation data) did the experiment record in the truncated remainder of the artifact?

## experiment_9978_v841_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This administrative reconciliation receipt (`claim_scope`: "Administrative reconciliation only; no scientific success inferred.") makes no comparative scientific claim and reports `honest_verdict`: "blocked_v841_upstream_reconciliation" alongside per-slot upstream diagnostics in `outcome_rows`, `acl_cohort_and_shards_summary.eligibility_blocker`, `pad1024_runtime_summary.blocker` (`gate_check_summary` and `gates_evaluated`), and passing local validation checks in `gate_check_summary`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none
