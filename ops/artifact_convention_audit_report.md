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

## experiment_9298_validation_remediation.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Exp9298 was blocked at `conductor_pre_gate` (`honest_verdict`: `blocked_gate_check_failed`) because both required `exp9297-contract` upstream gate checks (`contract_ready_score` and `replay_authority_ready_score`) returned `0` instead of the expected `1`.

## WHAT IS MISSING
nothing (checked `status`, `honest_verdict`, `blocked_reason`, `blocked_at_layer`, `gate_check_summary`, `blocked_diagnostic_contract`, and the full per-gate list in `gates_evaluated`, which records `upstream`, `artifact_field`, `op`, `expected`, `expected_type`, `actual`, `actual_type`, `passed`, `reason`, `artifact_path`, and `artifact_sha256` for both failed checks).

## THE CHECK A READER CANNOT DO
none

## experiment_9300_v791_victris_conformal_belief_bot.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
The artifact reports an honest null (`honest_verdict`: `"complete_null_victris_conformal_belief_qualified_no_arena_sim"`, `independent_generalization_score`: `0`, `heldout_matches_played`: `0`) claiming only offline qualification of its belief tracker, online ACI conformal risk policy, and sub-5ms zero-LLM bot bundle on a synthetic tactical fixture because the `arena_sim` simulator wheel is absent.

## WHAT IS MISSING
nothing — all fields needed to audit the headline honest-null claim and its missing-simulator block are present: `honest_verdict`, `claim_scope`, `arena_sim_installed`, `heldout_matches_played`, `heldout_summary`, `gate_check_summary` (which explicitly records failed `arena_sim_module_import` with `observed: false` and `arena_sim_wheel_sha256` with `observed: "missing_file"`), `preconditions_checked` (`arena_sim_simulator` with `arena_sim_origin: "missing_module"`), `belief_tracking_rows`, `conformal_risk_rows`, `adaptation_round_rows`, `ensemble_calibration_rows`, `archive_versions`, `owned_statement_coverage`, and per-unit `rows` (`victris_synth_00` through `victris_synth_15` visible before the pasted JSON truncates).

## THE CHECK A READER CANNOT DO
none

## experiment_9311_v792_contract.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be identified because the JSON document is truncated mid-object before any verdict, outcome, or results section appears.

## WHAT IS MISSING
The entire remainder of the alphabetically sorted JSON after `ca_ocrc_protocol_reference` is cut off (inside `ca_ocrc_protocol_reference.proxy_delay_seeds`, mid-entry for `"qid": "hotpotqa_s00894"`, `"sibling": "gemma-2-9b"`, before reaching `proxy_delay_seed_count: 150`). Only the keys `MODEL_SPECS`, `acceptance_gates`, `activation_authorized`, `ambiguity_masks_reference`, `archive_lag`, `attempted_count`, and the partial `ca_ocrc_protocol_reference` are present; all downstream fields a reader would need—such as `verdict`, `status`, `gate_check_summary`, `results`, `metrics`, or per-unit outcome rows—are missing due to truncation.

## THE CHECK A READER CANNOT DO
Did this artifact ultimately report a comparative claim (and if so, include per-unit outcome rows) or a blocked/gated verdict (and if so, record which check failed and its observed value in a field like `gate_check_summary`) in the truncated portion of the JSON?

## experiment_9312_validation_remediation.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Exp9312 was blocked at the `conductor_pre_gate` layer because 1 of 2 evaluated upstream gate checks failed (`exp9311-contract.contract_ready_score` observed `0` against expected `== 1`).

## WHAT IS MISSING
nothing — all required diagnostic fields for a blocked artifact are present, including `status`, `honest_verdict`, `gate_check_summary`, `blocked_reason`, `failed_upstream`, `failed_field`, `failed_operator`, `failed_expected`, `failed_observed`, `failed_evidence_path`, `failed_evidence_sha256`, `blocked_diagnostic_contract`, `blocked_at_layer`, and the per-gate entries in `gates_evaluated`.

## THE CHECK A READER CANNOT DO
none

## experiment_9314_v792_victris_td_calibration_replay.json

**CANNOT_DETERMINE**

> Audit-integrity guard: quoted field(s) ['victris_synth_06'] do not appear in the artifact, so this verdict was downgraded and must not be acted on.

## VERDICT
AGGREGATE_ONLY

## WHAT THE CLAIM IS
While recording an honest null on missing `arena_sim` matches (`honest_verdict`: `"complete_null_victris_td_calibration_qualified_no_arena_sim"`, `heldout_matches_played`: `0`, `independent_generalization_score`: `0`), the artifact claims comparative synthetic method qualification (`required_checks_passed`: `true` and `gate_check_summary` check `victris_td_calibration_controls`: `passed: true`) asserting that its multi-step TD(lambda) critic reduces Brier across H in [3, 5, 10] with continual-replay coverage retention, its corrupted-feedback ACI filter bounds miscoverage below the unfiltered baseline across epsilon in [0.0, 0.05, 0.10], its replay auditor confirms a 5-generation Bradley-Terry ordering (`v1` through `v5`), and its standalone bundle runs below 5 ms per tick.

## WHAT IS MISSING
- Per-match or pairwise head-to-head outcome rows underlying the 5-generation Bradley-Terry ranking: `replay_audit_rows` records only 5 aggregate version-level `bradley_terry_rating` and `bt_ci95` values (and `archive_versions` / `heldout_summary` have `null` win rates and `n: 0`), with no pairwise match-row key anywhere in the full top-level schema listed in `field_principles`.
- Per-tick corrupted-feedback ACI rows (explicitly required by `acceptance_gates.corrupted_feedback_aci_stability.principle`): `corrupted_feedback_rows` records only 3 aggregate rows (one per `corruption_epsilon` in `[0.0, 0.05, 0.1]`), where `filtered_miscoverage` is numerically identical to `unfiltered_miscoverage` at every epsilon (`0.145833`, `0.041667`, `0.0`), and no per-tick ACI table exists in `field_principles`.
- Per-episode TD(lambda) calibration trajectories, continual-replay regime-shift coverage rows, per-tick latencies, and the complete synthetic fixture table: `adaptation_round_rows` contains only 3 aggregate round summaries (`initial_brier`, `calibrated_brier`, `pairwise_brier`) with no continual-replay coverage metric, and the provided artifact is truncated mid-object in `rows` at `victris_synth_06`, cutting off the remaining per-unit `rows` as well as `td_calibration_rows`, `tick_latency_rows`, `scientific_effect_measured`, `verdict_class`, and `victris_td_calibration_ready_score` listed in `field_principles` (even though `ensemble_calibration_rows`, `preconditions_checked`, and `gate_check_summary` are present).

## THE CHECK A READER CANNOT DO
Whether the claimed 5-generation Bradley-Terry ordering (`976.76` to `2015.45` in `replay_audit_rows`) and the supposedly passing corrupted-feedback ACI filter (`corrupted_feedback_rows`, where aggregate `filtered_miscoverage` equals `unfiltered_miscoverage` on every epsilon) reflect real per-match and per-tick improvements rather than unverified pairwise inputs or a degenerate/no-op filter.

## experiment_9325_v793_contract.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The headline claim cannot be read because the JSON artifact is truncated mid-object before any verdict, status, summary, or results fields appear.

## WHAT IS MISSING
The artifact is alphabetically sorted by top-level key and only contains `MODEL_SPECS`, `acceptance_gates`, `activation_authorized`, `ambiguity_masks_reference`, `archive_lag`, `attempted_count`, and a truncated `ca_ocrc_protocol_reference` (whose `proxy_delay_seeds` array cuts off mid-entry at `"qid": "hotpotqa_s00894"`, `"sibling": "gemma-2-9b"`, well short of `proxy_delay_seed_count: 150`). Missing are the remainder of `ca_ocrc_protocol_reference` and every subsequent top-level key after `ca_*`, including any `verdict`, `status`, `gate_check_summary`, `summary`, `results`, `metrics`, or per-unit outcome rows.

## THE CHECK A READER CANNOT DO
Does the truncated remainder of this artifact record a comparative claim or a blocked verdict (for instance corresponding to `activation_authorized: false` and `attempted_count: 14`), and if so, does it include per-unit outcome rows or a `gate_check_summary` diagnostic to verify that claim?

## experiment_9326_v793_validation_remediation.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
The artifact claims that v793 validation infrastructure remediation was disqualified (`honest_verdict`: `"complete_disqualified_v793_validation_remediation"`, `required_checks_passed`: `false`) with 17 of 22 attempted units completing and 5 failing, while explicitly making no model or independent scientific generalization claim (`claim_scope.scope`).

## WHAT IS MISSING
Nothing is missing to check the headline disqualification claim: `acceptance_gates` identifies the two failed conjunctive gates (`remediated_shards` and `owned_validation_and_coverage`), `gate_check_summary` records all 23 passing upstream/precondition/baseline checks, `defect_remediation_rows` records per-defect `before_failures` and `after_failures` for all 5 defect buckets (including `defect_4_substrate_precedence_and_v784_cli` with `after_failures: 1`, `passed: false`), `remediated_shard_rows.summary_rows` records all 17 per-shard outcomes pinpointing the exact 5 failing shards (`shard_consumers_v784`, `historical_successor_v790`, `historical_successor_v791`, `historical_successor_v792`, `exp9270_corpus_prefilter_parity`) with their observed `exit_code`, `failed_nodes`, `error_nodes`, `missing`, and `censored` counts, and `rows` records per-unit rows (though the provided JSON excerpt is truncated mid-entry on row 21, cutting off row 22 and trailing fields listed in `field_principles` such as `validation_receipts`, `verdict_class`, and `shard_remediation_ready_score`).

## THE CHECK A READER CANNOT DO
Because the excerpt is truncated before `validation_receipts`, a reader cannot see from this excerpt alone which specific sub-check(s) inside the second failed gate `acceptance_gates.owned_validation_and_coverage` (statement coverage, Ruff, mypy, spec coverage, or private CLI) failed, even though the headline disqualification is already fully verifiable from `remediated_shard_rows.summary_rows`.

## experiment_9327_forward_qualification.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9327 was blocked at the conductor pre-gate because upstream artifact `exp9326-validation-remediation` reported `shard_remediation_ready_score` equal to `0` rather than the expected `1`.

## WHAT IS MISSING
nothing — the artifact makes no comparative claim and includes full blocker diagnostics across `status`, `honest_verdict`, `blocked_reason`, `failed_upstream`, `failed_field`, `failed_operator`, `failed_expected`, `failed_observed`, `failed_evidence_path`, `failed_evidence_sha256`, `blocked_diagnostic_contract`, `gate_check_summary`, `gates_evaluated`, and `blocked_at_layer`.

## THE CHECK A READER CANNOT DO
none
