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

## experiment_10119_v852_victris_hallufield_cpr_funkanlite_fes.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The headline claim cannot be read because the JSON artifact is truncated mid-file; the only scope fields visible are `claim_scope` ("offline finite-controller qualification; no external arena-strength evidence") and `arena_strength_established: false`, with no verdict, gate status, or comparative result present before the cutoff.

## WHAT IS MISSING
Only the alphabetically early top-level fields `MODEL_SPECS`, `archive_versions`, `arena_sim_installed`, `arena_strength_established`, `claim_scope`, and a truncated `conformal_elo_summary` (containing `assumption`, `calibration_n`, `calibration_seed`, `calibration_traces`, `evaluation_n`, `evaluation_seed`, and an incomplete `evaluation_traces` cut off mid-number `0.7153846` inside `v4_exp9300`) are present. Missing due to truncation are: the rest of `conformal_elo_summary.evaluation_traces` (the remainder of `v4_exp9300` and versions `v5_exp9314` through `v53_exp10119`), any summary/conformal output fields following `evaluation_traces` inside `conformal_elo_summary`, and all top-level fields after `conformal_elo_summary` (including whatever verdict, gate/qualification outcome, `gate_check_summary`, comparative metrics, or per-unit result rows the artifact records).

## THE CHECK A READER CANNOT DO
What headline claim or gate/qualification verdict (pass, fail, null, or blocked) does this artifact actually make, and is it supported by the complete `evaluation_traces` and any corresponding per-unit rows or blocker diagnostics?

## experiment_10120_v852_ragtruth_summary_rust_parity.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Independent safe Rust float64 replay achieves exact decision parity (`decision_agreement_exact: true`, `decision_agreement_rate: 1.0`) and numerical parity (`max_abs_parity_diff_overall: 2.1316282072803006e-14`) with Python across all 510 RAGTruth Summary items (28 item heads and 4 token heads) under `honest_verdict: "complete_positive_v852_ragtruth_summary_rust_parity"`, while explicitly disclaiming efficacy, speedup (`timing_is_gate: false`), and a formal Kani proof.

## WHAT IS MISSING
nothing — the artifact is not blocked (all 17 checks in `gate_check_summary` have `passed: true`, including `cold_replay`, `verifier_check`, and `row_lint`; unrelated repo-wide failures in `health_run` are explicitly marked `affects_gate: false`) and provides both top-level parity metrics (`decision_agreement_exact`, `decision_agreement_rate`, `max_abs_parity_diff_overall`, `parity_summary`, `native_receipt`, `numerical_diagnostics`) and per-item records in `per_unit_rows` (`item_id`, `static_role`, `head_count`, `token_head_count`, `decision_agreement_rate`, and per-item `parity_summary` with `prob_all_heads_diff` and `tok_head_diff`). (Note only that the pasted JSON excerpt is truncated mid-key at row 82 of `item_count: 510` inside `per_unit_rows`.)

## THE CHECK A READER CANNOT DO
none (from the artifact's structure, per-item parity and decision agreement are recorded alongside aggregate summaries and gate receipts; the only check prevented by the pasted text itself is inspecting rows 82–510 of `per_unit_rows`, including any non-`TRAIN180` items, due to excerpt truncation).

## experiment_10121_v852_ragtruth_qa_rust_parity.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
The artifact claims (`honest_verdict`: `"complete_positive_v852_ragtruth_qa_rust_parity"`) that an independent safe Rust float64 replay achieves numerical parity (`max_abs_parity_diff_overall`: `5.684341886080802e-14`) and exact decision agreement (`decision_agreement_exact`: `true`) with Python across 600 RAGTruth QA items, 29 item heads, 5 token heads, and CAL risk statistics, while explicitly disclaiming any efficacy, speedup, or formal Kani proof claim (`methodology`, `descriptive_speedup_summary.timing_is_gate`: `false`).

## WHAT IS MISSING
nothing -- the artifact is not blocked (all 17 entries in `gate_check_summary` have `"passed": true`, while `health_run` has `"affects_gate": false`), makes no comparative efficacy claim, reports worst-case max differences across all 13 metrics in `parity_summary`, and records per-item rows in `per_unit_rows` (`item_id`, `static_role`, `head_count`, `token_head_count`, `decision_agreement_exact`, and per-item `parity_summary` with `prob_all_heads_diff` and `tok_head_diff`), with only the pasted prompt excerpt truncated mid-array at row 93 (`"ragtruth:14655"`) of `item_count`: `600`.

## THE CHECK A READER CANNOT DO
none

## experiment_10122_v852_mmlu_logits_a.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Cannot be determined because the artifact JSON is truncated inside `current_work_receipt` before any verdict, gate, summary, or results section appears.

## WHAT IS MISSING
Only the opening alphabetically sorted top-level keys are present: `MODEL_SPECS`, `blocker` (`null`), `checkpoint_resume_max_abs_diff` (`0.0`), `concurrent_model_count` (`1`), and the beginning of `current_work_receipt` (`MODEL_SPECS` and `current_invocation_events`, truncated mid-string at `call_id` `"210"` on `"run_id": "`). The entire remainder of the JSON object is missing, so any headline claim, verdict/gate fields (e.g., `verdict`, `gate_check_summary`, `summary`, `results`, `metrics`), and any per-unit rows (including any per-unit records backing `checkpoint_resume_max_abs_diff` or any downstream comparative evaluation) cannot be inspected.

## THE CHECK A READER CANNOT DO
What headline claim or gate verdict (if any) did this run record after `current_work_receipt`, and does the truncated remainder of the artifact include per-unit rows supporting it?

## experiment_10123_v852_mmlu_logits_b.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The visible portion of the artifact reports a blocked run (`"blocker": "gate_failed:verifier_check"`) and `"checkpoint_resume_max_abs_diff": 0.0`, but the JSON is truncated mid-object before any final verdict or remaining claims appear.

## WHAT IS MISSING
The artifact is cut off mid-value inside `"current_work_receipt"` -> `"current_invocation_events"` at `"call_id": "210"` (`"owner_pid": 2617`), leaving only the top-level fields `"MODEL_SPECS"`, `"blocker"`, `"checkpoint_resume_max_abs_diff"`, `"concurrent_model_count"`, and the partial `"current_work_receipt"` (which itself only shows `"MODEL_SPECS"` and an incomplete `"current_invocation_events"` list). Because the top-level keys are sorted alphabetically and truncated under `"current_work_receipt"`, all subsequent fields are missing—most critically `"gate_check_summary"` (or any diagnostic field specifying which verifier check failed and what value it saw), `"verdict"`, and any comparative metrics or per-unit rows.

## THE CHECK A READER CANNOT DO
Does the untruncated artifact record a diagnostic (such as `gate_check_summary`) showing which specific verifier check failed and what value triggered `"blocker": "gate_failed:verifier_check"`, or is that diagnostic absent?

## experiment_10124_v852_mmlu_logits_c.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be determined because the JSON is truncated mid-string inside `current_work_receipt.current_invocation_events` before any verdict, gate, summary, or result fields appear.

## WHAT IS MISSING
The entire remainder of the JSON document after the truncated `"run_id": "` entry at `call_id` `"210"` inside `current_work_receipt.current_invocation_events`—specifically any fields encoding the experiment's verdict, headline claim, gate status or diagnostics (e.g., `gate_check_summary`), aggregate metrics, and per-unit rows; the only top-level fields present in the visible prefix are `MODEL_SPECS`, `blocker` (`null`), `checkpoint_resume_max_abs_diff` (`0.0`), `concurrent_model_count` (`1`), and the partial `current_work_receipt` (`MODEL_SPECS`, `current_invocation_events`).

## THE CHECK A READER CANNOT DO
Whether this artifact makes a comparative claim backed by per-unit rows, reports only aggregates, makes no claim, or records a gated/blocked verdict with or without diagnostics, since the JSON cuts off in the `c`-prefixed keys before any outcome or metric fields are shown.

## experiment_10125_mmlu_admission.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Exp10125 was blocked at `conductor_pre_gate` (`blocked_gate_check_failed`) because 1 of 4 upstream readiness gates failed: `exp10123-mmlu-logits-b.mmlu_logits_b_ready_score` was `0.0` instead of the expected `1`.

## WHAT IS MISSING
nothing — all diagnostic details required to verify the block are present in `status`, `honest_verdict`, `blocked_at_layer`, `blocked_reason`, `failed_upstream`, `failed_field`, `failed_operator`, `failed_expected`, `failed_observed`, `failed_evidence_path`, `failed_evidence_sha256`, `blocked_diagnostic_contract`, `gate_check_summary`, and the full 4-entry `gates_evaluated` list.

## THE CHECK A READER CANNOT DO
none

## experiment_10130_v852_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This administrative reconciliation artifact (`experiment_id`: 10130, `claim_scope`: "Administrative reconciliation only. No scientific success is inferred.") makes no comparative scientific claim and instead reports `honest_verdict`: "blocked_v852_upstream_reconciliation", documenting via `gate_check_summary.checks` and `gate_check_summary.upstream_blockers` that all owned validation checks passed while six upstream dependencies blocked reconciliation (Exp 10123 failed `verifier_check` with `spot_check_max_abs_logit_error=0.0`, Exp 10125 failed `conductor_pre_gate` on `mmlu_logits_b_ready_score` with `actual=0.0 == expected=1`, and Exps 10126–10129 had `disposition`: "missing" / `blocked_missing_producer`).

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none
