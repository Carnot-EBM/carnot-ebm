# Artifact convention audit

Can a stranger CHECK each artifact's claim, or must they trust it? Two conventions:
a comparative claim records PER-UNIT ROWS; a blocked verdict records WHY.

This audit never edits an artifact and never blocks anything. It surfaces; the operator
decides. Verdicts downgraded to CANNOT_DETERMINE by the audit-integrity guard rest on
evidence the reviewer could not have read -- do NOT act on them.

| verdict | count |
|---|---|
| CHECKABLE | 6 |
| CANNOT_DETERMINE | 2 |

## experiment_9635_v815_forward_qualification.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
In the visible prefix, the artifact reports `forward_validation_ready_score: 1` and 9 of 9 required checks passing in `gate_check_summary` for `experiment_id: 9635`, but the JSON is truncated before any top-level `verdict` or post-`gating_checks` results appear.

## WHAT IS MISSING
The artifact is cut off mid-string inside the 9th entry of `gating_checks` (`stderr_reference.path`), omitting the rest of the JSON file. Because the top-level keys present (`MODEL_SPECS`, `current_work_receipts`, `duration_s`, `experiment_id`, `field_principles`, `flagged_adversarial`, `forward_validation_ready_score`, `gate_check_summary`, `gate_policy`, `gating_checks`) are sorted alphabetically, every top-level field starting with `h`–`z` is missing—including any `verdict`, `status`, `summary`, `results`, `metrics`, or per-unit rows. In addition, the 9 receipts in `current_work_receipts` account for only ~81.2 seconds of `duration_s` (`865.4702170749661`), leaving ~784 seconds of execution and whatever fields recorded it absent from the provided text.

## THE CHECK A READER CANNOT DO
What `verdict` or outputs—including whatever ran during the ~784 seconds of `duration_s` not covered by `current_work_receipts`—appear in the truncated portion of the artifact after `gating_checks`, and do those missing fields make an unsupported comparative claim or report an undiagnosed blocker?

## experiment_9636_v815_victris_pitmonitor_evalue_guard.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This is an honest null (`honest_verdict: "complete_null_victris_v16_pitmonitor_evalue_guard"`) reporting synthetic methods diagnostics only, with no live held-out matches (`arena_sim_installed: false`, `heldout_matches_played: 0`) and all nine milestone checks passing in `gate_check_summary`.

## WHAT IS MISSING
Nothing is missing for the headline honest-null claim: `honest_verdict`, `claim_scope`, `heldout_matches_played`, `heldout_rows`, `gate_check_summary` (all 9 checks `passed: true`), `health_run` (`affects_gate: false`, with full timeout diagnostics), `lineage_record`, `owned_statement_coverage`, `conformal_elo_rows` (all 16 versions), `fixture_utility_rows` (16x24 matrix), `confounded_conformal_rows`, `e2e_calibration_rows`, `evalue_margin_rows`, and the start of `per_unit_rows` are all present and inspectable (for example, `conformal_elo_rows` and `fixture_utility_rows` let a reader verify directly that `v16_exp9636` is identical to `v11`–`v14` at 1517.7494 and below `v1`–`v3` at 1547.9555). Note only that the provided artifact text is truncated mid-array inside the second element of `per_unit_rows` (`changepoint_posterior`), cutting off later keys declared in `field_principles` such as `pitmonitor_rows`, `tick_latency_rows`, `tick_latency_measurements`, `within_1000ms_budget`, `validation`, `validation_receipts`, `verdict_class`, and `victris_v16_ready_score`.

## THE CHECK A READER CANNOT DO
Because the artifact text is truncated mid-`per_unit_rows`, a reader cannot inspect the truncated tail fields (`tick_latency_rows`, `validation_receipts`, and the remaining `per_unit_rows`/`pitmonitor_rows`) to independently verify the `external_1000ms_reply_budget`, `cold_replay`, and remaining `pitmonitor_rows` checks in `gate_check_summary`, though no comparative claim is being made and no blocker lacks diagnostics.

## experiment_9637_v815_logit_runtime.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
The artifact makes no comparative performance claim (`claim_scope.allowed_claims` is restricted to `"runtime capability and resource measurements only"`) and reports that the frozen GGUF logit runtime qualification is blocked (`honest_verdict`: `"complete_measured_frozen_logit_runtime_blocked"`, `logit_runtime_ready_score`: `0`).

## WHAT IS MISSING
nothing — `acceptance_gates`, `gate_check_summary`, and `per_unit_rows` are present and explicitly identify the failing gates (`runtime` and `shard_resources`), six specific failed unit parity checks (`rows.*.parity` with `expected: true`, `observed: false`, `passed: false`), and per-unit numerical diagnostics (`condition: "serial_vs_chunk128"`, `parity: false`, `max_abs_error: 0.7608003616333008` and `6.3755820989608765`, though the pasted JSON itself is truncated mid-array in the second `per_unit_rows` entry).

## THE CHECK A READER CANNOT DO
none

## experiment_9638_logits_a.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Exp9638 was blocked at `conductor_pre_gate` (`honest_verdict`: `blocked_gate_check_failed`) because 2 of 3 upstream gate checks failed (`exp9637-logit-runtime.logit_runtime_ready_score` and `exp9637-logit-runtime.shard_feasible_score` each observed `0` vs expected `1`), as fully documented in `gate_check_summary`, `blocked_diagnostic_contract`, and `gates_evaluated`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9639_logits_b.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Exp9639 was blocked at `conductor_pre_gate` (`status: "blocked"`, `honest_verdict: "blocked_gate_check_failed"`) because 2 of 3 upstream checks recorded in `gates_evaluated`, `gate_check_summary`, and `blocked_diagnostic_contract` failed (`exp9637-logit-runtime.logit_runtime_ready_score` and `exp9637-logit-runtime.shard_feasible_score` observed `0` vs expected `1`).

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9640_logits_c.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9640 was blocked at `conductor_pre_gate` because 2 of 3 upstream readiness gates failed (`exp9637-logit-runtime.logit_runtime_ready_score` and `exp9637-logit-runtime.shard_feasible_score` both returned `0` instead of the expected `1`).

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9645_complete_cost.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9645 was blocked at the `conductor_pre_gate` layer (`honest_verdict`: `blocked_gate_check_failed`) because the required upstream gate `exp9637-logit-runtime.logit_runtime_ready_score` observed `0` instead of the expected `1`.

## WHAT IS MISSING
nothing (all required blocker diagnostics are recorded across `status`, `honest_verdict`, `blocked_at_layer`, `blocked_reason`, `failed_upstream`, `failed_field`, `failed_operator`, `failed_expected`, `failed_observed`, `failed_evidence_path`, `failed_evidence_sha256`, `blocked_diagnostic_contract`, `gate_check_summary`, and `gates_evaluated`)

## THE CHECK A READER CANNOT DO
none

## experiment_9646_v815_capstone.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Cannot be determined because the JSON artifact is truncated mid-array inside `ca_ocrc_summary.ca_ocrc_protocol_reference.proxy_delay_seeds` before any top-level verdict, headline claim, or gate evaluation results appear (the only visible status fields are `ca_ocrc_summary.branches.capacity_1`, `capacity_2`, and `capacity_5`, each marked `"status": "blocked"` with `"censor_reason": "missing_frozen_scientific_predictions"`).

## WHAT IS MISSING
The artifact contains only the top-level keys `MODEL_SPECS`, `acceptance_gates` (`accounting`, `compactness`, `independence`, `validation`), and an incomplete `ca_ocrc_summary` (`branches` and a truncated `ca_ocrc_protocol_reference.proxy_delay_seeds` array that cuts off at an unclosed `{` after the `hotpotqa_s00894` / `llama3-8b` / `stream_08` entry, omitting the rest of the `proxy_delay_seed_count: 150` entries). Because the file is truncated alphabetically mid-way through `ca_ocrc_summary`, all subsequent top-level fields are missing: the overall headline claim / verdict / status, `gate_check_summary` (or observed values against the conditions declared in `acceptance_gates`, such as `independent_generalization_score` and the "fourteen exact ordered outcomes"), any comparative metrics, and any per-unit outcome rows or overall blocker diagnostics.

## THE CHECK A READER CANNOT DO
What headline claim or overall verdict did the truncated remainder of this artifact emit—and did it back that verdict with per-unit outcome rows (for any comparative claim) or concrete failing check names and observed values (for any blocked verdict)?
