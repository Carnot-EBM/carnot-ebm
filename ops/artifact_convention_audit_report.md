# Artifact convention audit

Can a stranger CHECK each artifact's claim, or must they trust it? Two conventions:
a comparative claim records PER-UNIT ROWS; a blocked verdict records WHY.

This audit never edits an artifact and never blocks anything. It surfaces; the operator
decides. Verdicts downgraded to CANNOT_DETERMINE by the audit-integrity guard rest on
evidence the reviewer could not have read -- do NOT act on them.

| verdict | count |
|---|---|
| CHECKABLE | 3 |
| CANNOT_DETERMINE | 5 |

## experiment_9993_v843_contract.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline verdict is cut off by truncation, though the visible prefix reports `contract_ready_score: 1`, `gate_check_summary` with 10 of 10 required checks passed, and an embedded `verifier_report` listing `honest_verdict: "complete_disqualified_v843_contract"`.

## WHAT IS MISSING
The JSON payload is truncated mid-string inside `health_run.receipts[0].argv` (`"tests/python/test_v815_capsto"`). Only alphabetically early top-level keys are present (`MODEL_SPECS`, `cached_manifest_profile`, `compact_table_references`, `contract_ready_score`, `current_work_receipts`, `diagnostic_only`, `diagnostic_v840_exp9961_summary`, `duration_s`, `experiment_id`, `flagged_adversarial`, `full_task_objects`, `gate_check_summary`, `gate_policy`, `gating_checks`, `generated_tokens`, and the start of `health_run`). Every top-level field alphabetically after `health_run` is missing—most critically the top-level `verdict`, any `results`, `rows`, `metrics`, `summary`, or `status` fields, the rest of `health_run` (where `receipts[0].actual_exit` is `-9`), any explanation for `gating_checks[8].verifier_report.reports[0].honest_verdict` being `"complete_disqualified_v843_contract"`, and the contents of the external `authority_tables.json` pointed to by `compact_table_references`.

## THE CHECK A READER CANNOT DO
What is the artifact's actual top-level `verdict`, and does the truncated portion after `health_run` make a comparative or blocked/disqualified claim with (or without) per-unit rows or a diagnostic explanation reconciling `contract_ready_score: 1` and `gate_check_summary` (10/10 passed) with `"complete_disqualified_v843_contract"`?

## experiment_9994_v843_wiki_cohort_authority.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
No comparative claim: this is a cohort-sealing and pre-registration scaffolding receipt (`honest_verdict`: `"complete_positive_v843_wiki_cohort_authority"`) with no model loaded (`inference_substrate_class`: `"no_model_load"`, `generated_tokens`: `0`, `MODEL_SPECS`: `[]`) and explicitly `"No inference or efficacy claim."` in `methodology`.

## WHAT IS MISSING
nothing (inspected `honest_verdict`, `methodology`, `inference_substrate_class`, `generated_tokens`, `MODEL_SPECS`, `gate_check_summary`, `health_run`, `cohort_size`, `class_counts`, `eligible_split_class_counts`, `excluded_counts`, `evaluator_vault_unopened`, `evaluator_vault_reference`, and `per_unit_rows`).

## THE CHECK A READER CANNOT DO
none

## experiment_9995_v843_victris_pace_caci_cpv_smooth.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be read because the JSON is truncated mid-array before any verdict, gate result, or summary claim appears, leaving only `claim_scope` (`"offline finite-controller qualification; no external arena-strength evidence"`).

## WHAT IS MISSING
The artifact only contains the alphabetically early top-level fields `MODEL_SPECS`, `archive_versions`, `arena_sim_installed`, `arena_strength_established`, `claim_scope`, and a truncated `conformal_elo_summary` (which includes `assumption`, `calibration_n`, `calibration_seed`, `calibration_traces`, `evaluation_n`, `evaluation_seed`, and an incomplete `evaluation_traces` that cuts off inside the 8th element's `values` array after `v7_exp9510`). Missing due to truncation are: the remaining 37 entries of `conformal_elo_summary.evaluation_traces` (`v8_exp9524` through `v44_exp9995`), any conformal bound/coverage/Elo summary fields inside `conformal_elo_summary`, and all subsequent top-level fields containing the verdict, comparative claim or metrics, or any blocker/diagnostic field such as `gate_check_summary`.

## THE CHECK A READER CANNOT DO
What headline claim, comparative result, or blocked/gated verdict did this run report, and do the truncated `evaluation_traces` (`v8_exp9524`–`v44_exp9995`) and missing summary/gate fields support it?

## experiment_9996_v843_wiki_logits_a.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Unknown because the JSON artifact is truncated mid-hash before any headline claim, verdict, or experimental results appear (only a partial `checkpoint_resume_summary` reporting `max_abs_diff: 0.0` across 300 checkpoints is visible).

## WHAT IS MISSING
The remainder of the artifact past `checkpoint_resume_summary.references[222].sha256`, where the JSON cuts off mid-string (`222.jsonl` of `checkpoint_count: 300`). Only `"MODEL_SPECS"` and the incomplete `"checkpoint_resume_summary"` (`"basis"`, `"checkpoint_count"`, `"max_abs_diff"`, and a truncated `"references"` array) are present; all subsequent top-level fields—including any verdict/status field, headline comparative claim, `gate_check_summary` or blocker diagnostic, aggregate metrics, and per-unit result rows—are absent due to truncation.

## THE CHECK A READER CANNOT DO
Whether the full artifact makes a comparative claim with per-unit rows, reports a blocked state with a recorded diagnostic, or makes no comparative claim at all, since every field following the truncated `checkpoint_resume_summary.references` array is missing.

## experiment_9997_v843_wiki_logits_b.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be determined because the JSON is truncated mid-value inside `checkpoint_resume_summary.references` (only `MODEL_SPECS` and a partial `checkpoint_resume_summary` reporting `max_abs_diff: 0.0` across `checkpoint_count: 300` are visible).

## WHAT IS MISSING
Only top-level fields `MODEL_SPECS` and a truncated `checkpoint_resume_summary` (containing `basis`, `checkpoint_count`, `max_abs_diff`, and `references` entries with `path` and `sha256` from `000.jsonl` through a cut-off `sha256` on `222.jsonl`) are present. Missing are the rest of `checkpoint_resume_summary.references` (`223.jsonl`–`299.jsonl`), any remaining keys inside `checkpoint_resume_summary`, and every top-level field that follows `checkpoint_resume_summary` (such as the experiment's verdict/status, headline claim or comparative metrics, per-unit rows, or `gate_check_summary`/blocker diagnostics).

## THE CHECK A READER CANNOT DO
Does the rest of this artifact make a comparative claim without per-unit rows, report a blocked verdict without a diagnostic, or record a checkable result?

## experiment_9998_v843_wiki_logits_c.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Cannot be determined because the artifact is truncated mid-JSON before any headline claim, verdict, or experimental results appear.

## WHAT IS MISSING
The entire remainder of the JSON artifact after the truncated `sha256` field of `222.jsonl` inside `checkpoint_resume_summary.references`. Only `MODEL_SPECS` and an incomplete `checkpoint_resume_summary` (containing `basis`, `checkpoint_count`: 300, `max_abs_diff`: 0.0, and the first 223 of 300 `references` entries) are present; all closing structure and subsequent top-level fields—such as the experiment's verdict/status, headline comparative metrics, per-unit rows, or `gate_check_summary`—are cut off.

## THE CHECK A READER CANNOT DO
A reader cannot determine what headline claim or verdict the experiment reached, nor check whether any comparative claim is supported by per-unit rows or whether any blocked status includes a failing check and observed value.

## experiment_9999_wiki_admission.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9999 was blocked at the `conductor_pre_gate` layer (`honest_verdict`: `"blocked_gate_check_failed"`) because 3 of 4 upstream readiness gates failed (`exp9996-wiki-logits-a`, `exp9997-wiki-logits-b`, and `exp9998-wiki-logits-c` each observed `0` when `1` was expected).

## WHAT IS MISSING
nothing (checked `status`, `honest_verdict`, `blocked_at_layer`, `gate_check_summary`, `blocked_reason`, `failed_upstream`, `failed_field`, `failed_operator`, `failed_expected`, `failed_observed`, `failed_evidence_path`, `failed_evidence_sha256`, `blocked_diagnostic_contract`, and the full per-gate list in `gates_evaluated`, which records every checked upstream gate, expected/actual values, pass/fail status, artifact paths, and SHA-256 hashes).

## THE CHECK A READER CANNOT DO
none

## experiment_10005_v843_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This is an administrative reconciliation capstone for milestone 2026.12.843 (`claim_scope`: "Administrative reconciliation only; no scientific success inferred.") reporting `honest_verdict`: "blocked_v843_upstream_reconciliation" because upstream slots 9999–10004 lack authenticated producers and slots 9996–9998 are disqualified, while all 10 owned checks in `gate_check_summary` passed.

## WHAT IS MISSING
nothing (checked `honest_verdict`, `claim_scope`, `methodology`, `outcome_rows`, `per_unit_rows`, `gate_check_summary`, `health_run`, `pad1024_runtime_summary`, and `publication_gate_snapshot`; all 13 reconciled slots 9993–10005 are recorded per-unit with exact `disposition`, `honest_verdict`, `producer_authenticated`, `reference`, and `diagnostic_reference` fields explaining the upstream block)

## THE CHECK A READER CANNOT DO
none
