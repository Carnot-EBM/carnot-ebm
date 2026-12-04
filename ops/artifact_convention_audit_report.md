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

## experiment_9760_v825_contract.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The visible prefix reports a passing contract-readiness receipt for `exp9760-contract` (`contract_ready_score: 1`, 8 of 8 `gate_check_summary` checks passed, `MODEL_SPECS: []`, `generated_tokens: 0`), but the artifact is truncated mid-JSON before any `verdict` or post-`health_run` headline claim fields appear.

## WHAT IS MISSING
The JSON ends abruptly mid-string inside `health_run.planned_tests.historical_v807` (`"tests/python/test_v807_contract`), cutting off the rest of `health_run` and every top-level key alphabetically after `health_run`—including any `verdict`, `status`, `summary`, `readiness`, `historical_scores`, `results`, or per-unit row fields—while the only present top-level keys are `MODEL_SPECS`, `compact_table_references` (which points only by path/hash to an external `authority_tables.json` not included inline), `contract_ready_score`, `current_work_receipts`, `duration_s`, `experiment_id`, `field_principles`, `flagged_adversarial`, `full_task_objects`, `gate_check_summary`, `gate_policy`, `gating_checks`, `generated_tokens`, and the truncated `health_run`.

## THE CHECK A READER CANNOT DO
Does the omitted remainder of this artifact (keys after `health_run`, such as `verdict`, `status`, or `historical_scores`) remain a pure scaffolding receipt with a passing non-comparative status, or does it report a blocked verdict or a comparative/aggregate claim without backing rows?

## experiment_9761_v825_pad512_runtime_determinism.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The headline claim cannot be determined because the artifact is truncated mid-JSON inside `current_work_receipts` before any overall verdict or summary appears (only `claim_scope` — "Finite six-unit dual-pass qualification; no population-zero error claim." — alongside `cross_process_rows` and `cpu_alignment_summary` are visible).

## WHAT IS MISSING
The remainder of the alphabetically keyed JSON object after `current_work_receipts` (cut off mid-entry in `current_invocation_events` at `call_id: "182"`), including any overall verdict/status field (`verdict`, `status`, `passed`), any `gate_check_summary` or pass/fail thresholds explaining why `cpu_alignment_summary.passed` is `false` (despite `correlations` Pearson values of 0.99816–0.99957 over `answer_token_count: 892`), and any remaining per-unit or dual-pass row tables beyond the visible `MODEL_SPECS`, `claim_scope`, `concurrent_model_count`, `cpu_alignment_summary`, `cpu_only_isolation_receipts`, and `cross_process_rows`.

## THE CHECK A READER CANNOT DO
Whether the experiment's overall verdict was pass, fail, or blocked—and whether the truncated portion of the artifact supplies the gate threshold/diagnostic and per-unit breakdown for `cpu_alignment_summary.passed: false`.

## experiment_9762_v825_victris_dasc_efficiency_phase.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The headline claim cannot be read because the JSON artifact is truncated mid-field before any verdict, summary, or gate outcome appears, leaving only `claim_scope` (`"offline mathematical qualification; synthetic Elo is not arena strength"`).

## WHAT IS MISSING
The artifact is cut off mid-key (`"ra`) inside the `trace` array of the first element of `dasc_rows`. Only the alphabetically early top-level fields `MODEL_SPECS`, `archive_versions`, `arena_sim_installed`, `arena_strength_established`, `claim_scope`, `conformal_elo_rows`, `current_work_receipts`, and the truncated start of `dasc_rows` are present. Missing are the rest of `dasc_rows` (other streams, seeds, or comparison/baseline rows) and every top-level field after `dasc_rows`—including any `verdict`, `status`, `gate_check_summary`, `summary`, or comparative/gate metrics—as well as any per-game or pairwise match rows behind `conformal_elo_rows` if the truncated claim compares versions by Elo.

## THE CHECK A READER CANNOT DO
A reader cannot determine what the experiment's verdict or comparative claim actually is—let alone check whether a claimed improvement rests on per-unit rows across streams, seeds, and baselines or whether a blocked verdict recorded the failing gate and observed value.

## experiment_9763_v825_halueval_general_cohort_authority.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This cohort-preparation receipt claims that an independent, uncontaminated HaluEval/general cohort was constructed and verified using CPU vocabulary-only tokenization (`honest_verdict`: `"complete_positive_v825_halueval_cohort"`, `independent_cohort_verified`: `true`, `cohort_authority_ready_score`: `1`), explicitly making no comparative or detector-efficacy claim (`methodology`).

## WHAT IS MISSING
nothing — `honest_verdict`, `methodology`, `cohort_authority_ready_score`, `independent_cohort_verified`, `eligible_candidate_count`, `excluded_counts`, `current_work_receipts`, `gate_check_summary` (all 10 gates `"passed": true`), and `per_unit_rows` are present (the pasted JSON is truncated partway through `per_unit_rows`, but the artifact is neither blocked nor making a comparative claim).

## THE CHECK A READER CANNOT DO
none

## experiment_9764_halueval_logits_a.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Exp9764 was blocked at the `conductor_pre_gate` layer because 1 of 3 upstream gate checks failed (`exp9761-pad512-runtime-determinism.pad512_runtime_ready_score` observed `0` instead of expected `1`).

## WHAT IS MISSING
nothing (inspected `status`, `honest_verdict`, `blocked_reason`, `failed_upstream`, `failed_field`, `failed_operator`, `failed_expected`, `failed_observed`, `failed_evidence_path`, `failed_evidence_sha256`, `blocked_diagnostic_contract`, `gate_check_summary`, `gates_evaluated`, and `blocked_at_layer`, which together record every evaluated gate, the failing check, its expected and observed values, and the upstream evidence pointer).

## THE CHECK A READER CANNOT DO
none

## experiment_9765_halueval_logits_b.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9765 was blocked at `conductor_pre_gate` (`status`: `"blocked"`, `honest_verdict`: `"blocked_gate_check_failed"`) because 1 of 3 upstream prerequisite gates in `gates_evaluated` failed: `exp9761-pad512-runtime-determinism.pad512_runtime_ready_score` observed `0` instead of the expected `1`, as recorded in `gate_check_summary`, `blocked_diagnostic_contract`, and the top-level `failed_*` fields with evidence path and SHA-256 hash.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9766_halueval_logits_c.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9766 was blocked at the `conductor_pre_gate` layer because 1 of 3 upstream prerequisite gates failed (`exp9761-pad512-runtime-determinism.pad512_runtime_ready_score` had observed value `0` instead of expected `1`).

## WHAT IS MISSING
nothing (present fields inspected: `status`, `honest_verdict`, `blocked_reason`, `blocked_at_layer`, `failed_upstream`, `failed_field`, `failed_operator`, `failed_expected`, `failed_observed`, `failed_evidence_path`, `failed_evidence_sha256`, `blocked_diagnostic_contract`, `gate_check_summary`, and `gates_evaluated`)

## THE CHECK A READER CANNOT DO
none

## experiment_9772_v825_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This synthesis-only capstone receipt claims only that administrative reconciliation of all 13 V825 milestone outcome slots succeeded (`honest_verdict`: "complete_positive_v825_reconciliation", `reconciliation_ready_score`: 1), while explicitly disclaiming any scientific or comparative claim (`claim_scope`: "Administrative reconciliation only; upstream nulls, blocks and missing measurements remain unchanged.", `current_science_paper_ready`: false).

## WHAT IS MISSING
nothing — the artifact is neither blocked nor making a comparative claim, and all relevant administrative records are present across `claim_scope`, `honest_verdict`, `verdict_class`, `sample_size_budget`, `per_unit_rows` (`outcome_rows`, `rows`), `gate_check_summary`, `owned_statement_coverage`, `publication_gates`, `health_run`, and the five domain summaries (`cost_summary`, `halueval_science_summary`, `pad512_runtime_summary`, `shifted_learning_summary`, `victris_summary`).

## THE CHECK A READER CANNOT DO
none
