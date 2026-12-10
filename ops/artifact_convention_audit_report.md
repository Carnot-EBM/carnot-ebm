# Artifact convention audit

Can a stranger CHECK each artifact's claim, or must they trust it? Two conventions:
a comparative claim records PER-UNIT ROWS; a blocked verdict records WHY.

This audit never edits an artifact and never blocks anything. It surfaces; the operator
decides. Verdicts downgraded to CANNOT_DETERMINE by the audit-integrity guard rest on
evidence the reviewer could not have read -- do NOT act on them.

| verdict | count |
|---|---|
| CHECKABLE | 4 |
| CANNOT_DETERMINE | 4 |

## experiment_10047_v847_contract.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The truncated excerpt records `contract_ready_score: 1` and ten passing entries in `current_work_receipts`, while the nested `adversarial` receipt's `verifier_report.reports[0].honest_verdict` reports `"complete_disqualified_v847_contract"`, leaving the artifact's own top-level headline claim cut off.

## WHAT IS MISSING
The artifact JSON is truncated mid-key (`"addressed`) inside `full_task_objects[0].prior_failures`. Because top-level keys are alphabetically sorted—only `MODEL_SPECS`, `cached_manifest_profile`, `compact_table_references`, `contract_ready_score`, `current_work_receipts`, `diagnostic_only`, `diagnostic_v846_references`, `duration_s`, `experiment_id`, `flagged_adversarial`, and the incomplete `full_task_objects` are present—everything alphabetically after `full_task_objects` is cut off. A reader cannot find the top-level verdict/status field (e.g., `verdict`, `honest_verdict`, or `status`), `gate_check_summary` (or any diagnostic detailing what failed if disqualified/blocked), any remaining gate/readiness score fields, or any top-level per-unit result rows (e.g., `per_unit_rows` or `rows`).

## THE CHECK A READER CANNOT DO
What is the artifact's actual top-level verdict, and if it is `"complete_disqualified_v847_contract"` (as reported for `cold_candidate.json` in `current_work_receipts[8].verifier_report.reports[0].honest_verdict`), which specific check failed and with what observed value despite `contract_ready_score: 1` and all ten `current_work_receipts` showing `passed: true`?

## experiment_10048_v847_ai2science_cohort_authority.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
The run was blocked during cohort synthesis without measuring efficacy because the `train` source file bytes differed from the approved SHA-256 digest (`honest_verdict`: `"blocked: source bytes differ from the approved digest"`).

## WHAT IS MISSING
nothing. The artifact makes no comparative claim (`scientific_efficacy_measured: false`, `forward_passes: 0`, `item_count: 0`), and the block is fully diagnosed across `verdict_class`, `honest_verdict`, `authentication_error`, `outside_checkout_cold_replay`, `gate_check_summary` (showing `outside_checkout_cold_replay` failed with `reason: "Source authentication blocked sealing"` and `cohort_admission` failed), `source_references`, and `per_unit_rows` / `rows` (which report per-split digest checks and show `unit_id: "train"` with `hash_matched: false`, `expected_sha256: "sha256:e488c1587ffdcfc8443f55c653488a95cd471c5790e0746c6bfe4cecf20962cb"`, and `observed_sha256: "sha256:e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb"`).

## THE CHECK A READER CANNOT DO
none

## experiment_10049_v847_victris_bbcrc_bcea_blocklock.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Cannot be determined because the artifact is truncated mid-JSON before any headline claim, verdict, or summary fields appear.

## WHAT IS MISSING
The remainder of the JSON document after `bbcrc_controller_summary.trace` (which cuts off mid-array at `batch_count: 3`, `pending_n: 2`, right after `"threshold": 0.25`), including any top-level verdict, headline claim, `gate_check_summary` / blocker diagnostics, and per-unit experiment results. Only the alphabetically earliest top-level fields — `MODEL_SPECS`, `archive_versions`, `arena_sim_installed`, `arena_strength_established`, and an incomplete `bbcrc_controller_summary` (`final`, `released_records`, `scope`, and a truncated `trace`) — are present.

## THE CHECK A READER CANNOT DO
Whether this run actually made a comparative claim (and backed it with per-unit rows) or exited blocked (and recorded which check failed), because all top-level keys after `bbcrc_controller_summary` are missing from the truncated artifact.

## experiment_10050_v847_causal_factorial_pad_vs_batch.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The visible excerpt reports zero cross-milestone drift against `exp10029` on `C0`/`C3` and a non-zero 2x2 factorial interaction (`(C3-C2)-(C1-C0)`) across 100 items, but the JSON is truncated before any headline claim, verdict, or gate outcome appears.

## WHAT IS MISSING
The artifact contains `MODEL_SPECS`, `benchmark_item_count` (100), and `causal_factorial_2x2_summary` (`conformal_score_definition`, `cross_milestone_drift_vs_exp10029`, `factorial_interaction`, `interaction_formula`, and the start of `per_item_rows`), including one complete item row (`gate_policy`, `item_id`, `cells`, `batch512`, `batch1024`, `padding512`, `padding1024`, `driftC0`, `driftC3`, `factorial_interaction`) and a second row cut off inside `cells.C3.probabilities`. Missing due to truncation are: the rest of item 2 and all of items 3–100 in `per_item_rows`, any remaining fields inside `causal_factorial_2x2_summary`, and all top-level fields alphabetically after `causal_factorial_2x2_summary` (such as the final status/verdict, headline claim, and any `gate_check_summary` or blocker diagnostic).

## THE CHECK A READER CANNOT DO
Whether the run passed, failed, or was blocked without a diagnostic—and whether the reported 100-item summary figures in `factorial_interaction` (`max_abs_conformal_score_diff` = 0.217609, `max_abs_logit_diff` = 15.891717) and `cross_milestone_drift_vs_exp10029` (`0.0` across `matched_item_count` = 100) hold across the missing 98+ items in `per_item_rows` rather than being driven by a single outlier or unverified items.

## experiment_10051_v847_codeagent_native_service_cost.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact is truncated mid-JSON inside `current_work_receipts` before any verdict, gate result, or headline claim appears—with all visible summaries (`adaptation_guard_overhead`, `amdahl_ceiling_summary`, `complete_service_latency_summary`) explicitly marked `"no efficacy claim"` or `"affects_gate": false`—so the headline claim cannot be determined.

## WHAT IS MISSING
The entire remainder of the alphabetically sorted JSON object after the mid-key cutoff (`"cal`) inside `current_work_receipts[0].current_invocation_events` is missing. Although top-level fields from `MODEL_SPECS` through `current_work_receipts` are present—including `adaptation_cost_ready_score` (`0`), `cost_inventory_ready_score` (`0`), `adaptation_items` (`180`), `benchmark_item_count` (`100`), `cold_model_load_timings_s`, `cross_process_max_abs_drift`, `amdahl_ceiling_summary`, and `complete_service_latency_summary`—a reader cannot see any subsequent fields (alphabetically `d`–`z`), specifically: the headline claim or gate/run outcome (`verdict`, `status`, etc.), any blocker diagnostic such as `gate_check_summary` explaining whether/why the two `*_ready_score` fields are `0`, and whether per-unit/per-item rows exist for the 100 benchmark items or 180 adaptation items summarized in `complete_service_latency_summary` and `adaptation_guard_overhead`.

## THE CHECK A READER CANNOT DO
Did this run report a comparative win or gate pass without per-item rows, get blocked without recording a failing check/value for `adaptation_cost_ready_score: 0` and `cost_inventory_ready_score: 0`, or record a complete diagnostic/per-unit breakdown in the truncated tail of the artifact?

## experiment_10052_ai2science_logits_a.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 10052 was blocked at the `conductor_pre_gate` layer because 1 of 2 upstream gate checks failed (`exp10048-ai2science-cohort-authority.ai2science_cohort_authority_ready_score` had observed value `0` instead of expected `1`).

## WHAT IS MISSING
nothing — `status`, `honest_verdict`, `blocked_reason`, `failed_upstream`, `failed_field`, `failed_operator`, `failed_expected`, `failed_observed`, `failed_evidence_path`, `failed_evidence_sha256`, `blocked_diagnostic_contract`, `gate_check_summary`, `gates_evaluated`, and `blocked_at_layer` are all present and record every evaluated gate and the exact failing check and value.

## THE CHECK A READER CANNOT DO
none

## experiment_10053_ai2science_logits_b.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 10053 was blocked at `conductor_pre_gate` (`honest_verdict`: `blocked_gate_check_failed`) because 1 of 2 upstream gates failed (`exp10048-ai2science-cohort-authority.ai2science_cohort_authority_ready_score` observed `0` vs expected `1`), as fully detailed in `gate_check_summary`, `gates_evaluated`, and `blocked_diagnostic_contract`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_10060_v847_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This capstone artifact (`experiment_id` 10060) makes no scientific or comparative efficacy claim (`claim_scope`: `"Administrative reconciliation only; no scientific success inferred."`) and reports an `honest_verdict` of `"blocked_v847_upstream_reconciliation"` because required upstream milestone artifacts are blocked, missing, or disqualified while local owned validation gates pass (`g1`–`g4`: `true`).

## WHAT IS MISSING
nothing — the artifact provides per-check results in `gate_check_summary` (all 10 owned checks passed with `exit_code: 0`) and explicit upstream blocker diagnostics in `outcome_rows`, `identity_issues`, and `continuation_decisions` (experiment 10048 recorded `"blocked: source bytes differ from the approved digest"`, experiments 10052–10059 recorded `"blocked_missing_producer"` with `producer_authenticated: false`, `reference.sha256: null`, and missing identity fields, and experiments 10050–10051 recorded `disposition: "disqualified"`).

## THE CHECK A READER CANNOT DO
none
