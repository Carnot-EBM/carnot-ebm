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

## experiment_10136_v853_mmlu_shifted_self_learning.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact is truncated mid-JSON before any verdict, gate result, or headline claim appears, so its headline claim cannot be read from this excerpt.

## WHAT IS MISSING
The JSON object is cut off mid-array inside `exaul_shadow_summary.trace` (at the 4th element of `answering_probability` on the 6th `ragtruth_qa` block), leaving only alphabetically early top-level keys visible: `MODEL_SPECS`, `block_count`, `ca_ocrc_shadow_summary`, `calibration_label_access_count`, `compcrc_shadow_summary`, `crash_recovery_receipts`, `delayed_block_count`, `duration_s`, `e2e_020_recovery_exit_code`, `e2e_020_recovery_max_abs_diff`, `evaluator_vault_opened`, `evaluator_vault_unopened`, and the partial `exaul_shadow_summary`. All top-level fields alphabetically after `exaul_shadow_summary` are missing, including any outcome/verdict field, `gate_check_summary`, comparative metrics, and per-unit or per-block evaluation rows for the main experiment.

## THE CHECK A READER CANNOT DO
Did this experiment report a comparative claim (and if so, are per-unit rows present to verify it) or end in a blocked/gated verdict (and if so, is a diagnostic reason recorded)?

## experiment_10137_v853_mmlu_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
On the sealed MMLU TEST300 audit (300 questions across 30 arms), the artifact's headline verdict is `"null"` (`honest_verdict: "null"`), claiming that `localized_contrastive_energy` and `combined_rich` fail to beat the `probability_length_rich` control on AUROC, Brier, and acceptance metrics, while `fes_free_energy_proxy` and `hallufield_thermo_energy` incur AUROC and Brier losses.

## WHAT IS MISSING
1. Inline per-unit rows (per-question predictions, scores, decisions, and ground-truth labels for each `independent TEST300 question`) are absent from what is written down: `combined_rich_fusion_summary`, `fes_proxy_summary`, `hallufield_thermo_summary`, `macro_discipline_stratification_summary`, `nineteen_source_transfer_summary`, `online_arm_metrics`, and `paired_bootstrap_contrasts` report only aggregate metrics (AUROC, Brier, bootstrap CIs, p-values, and acceptance counts across 300 items or 4 macro-discipline strata of 68–89 items). The actual unit-level data, conformal details, and labels are externalized to files not included in this message via `compact_sidecar_references.units`, `compact_sidecar_references.conformal` (also pointed to by `bcea_three_way_summary`, `conformal_and_tail_risk_audit_summary`, `cpr_conformal_summary`, and `geoca_conformal_summary`), and `opened_labels_reference`.
2. The rest of the artifact itself is missing due to truncation mid-key (`"holm_famil`) inside `paired_bootstrap_contrasts[1]`, cutting off the remaining contrasts in `paired_bootstrap_contrasts` (under `multiplicity.family_size: 94`) and every alphabetically subsequent top-level key—so a reader cannot see full-TEST300 arm metrics for the primary arms, any primary-gate summary, or verify whether any inline unit-level fields appear later in the JSON.

## THE CHECK A READER CANNOT DO
Did the `localized_contrastive_energy`, `combined_rich`, `fes_free_energy_proxy`, `hallufield_thermo_energy`, and `probability_length_rich` arms produce non-degenerate, distinct per-question scores across the 300 TEST300 items that actually yield the reported AUROC/Brier contrasts, bootstrap CIs, and universal `accepted_count: 0` (`abstain: 300`) behavior—and does the external `compact_sidecar_references.units` file (or the truncated tail of the JSON) even contain checkable per-question rows?

## experiment_10138_v853_mmlu_c2_complete_cost.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
In the visible prefix of this truncated JSON artifact, experiment 10138 reports complete-cost readiness (`c2_complete_cost_ready_score: 1`, `adaptation_cost_ready_score: 1`, `cost_inventory_ready_score: 1`) alongside aggregate `cais/mmlu` service latency and cross-family Amdahl comparisons with `RAGTruth Data2txt` (experiment 10106), but the artifact is cut off before its final verdict or gate summary appears.

## WHAT IS MISSING
The artifact is serialized with alphabetically sorted keys (`MODEL_SPECS`, then `adaptation_cost_ready_score` through `current_work_receipts`) and is truncated mid-token (`"transp`) inside `current_work_receipts` at `call_id: "954"` of `run_id: "0"`. Because everything after `current_work_receipts` (all keys `d`–`z`) is missing:
- Any overall verdict/status field and gate-level summary (such as `gate_check_summary` or the criteria backing `adaptation_cost_ready_score`, `c2_complete_cost_ready_score`, and `cost_inventory_ready_score`) are missing.
- Any per-item or per-block measurement rows for the `benchmark_item_count: 100` items, `adaptation_items: 360` items, or `completed_blocks: 12` blocks (needed to audit the aggregate numbers in `complete_service_latency_summary`, `complete_service_cost_summary`, `amdahl_ceiling_summary`, `cross_family_c2_amdahl_comparison`, and `adaptation_guard_overhead`) are absent from the visible prefix and cannot be confirmed present or absent in the cut-off remainder.
- The rest of `current_work_receipts` (including remaining `forward` events and runs corresponding to the three entries in `cold_model_load_timings_s`) is cut off.

## THE CHECK A READER CANNOT DO
Whether the full artifact actually passed or was blocked (with or without a diagnostic in `gate_check_summary`), and whether the truncated `d`–`z` keys contain per-item latency/cost rows for the 100 benchmark items and 12 adaptation blocks to verify the aggregate means and readiness scores or omit them entirely.

## experiment_10139_v853_mmlu_rust_parity.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
The independent safe Rust float64 implementation achieves numerical parity (`max_abs_parity_diff_overall: 5.684341886080802e-14`) and exact decision agreement (`decision_agreement_exact: true`, `decision_agreement_rate: 1.0`) with the Python implementation across all 900 MMLU items and 30 frozen heads (`honest_verdict: "complete_positive_v853_mmlu_rust_parity"`), with no efficacy or speedup claim (`methodology`, `descriptive_speedup_summary.timing_is_gate: false`).

## WHAT IS MISSING
nothing — the artifact is not blocked (all checks in `gate_check_summary`, including `cold_replay`, `verifier_check`, and `row_lint`, have `passed: true`, and `health_run` explicitly reports `affects_gate: false` along with `failed`, `failure_details`, and `timeouts`), makes no comparative efficacy or speed claim, and records per-item rows in `per_unit_rows` (`item_id`, `static_role`, `head_count`, `decision_agreement_exact`, and `parity_summary.prob_all_heads_diff`) alongside per-method max diffs in `parity_summary` and `max_abs_parity_diff_overall` (note only that the pasted JSON excerpt is truncated mid-`per_unit_rows` before all `item_count: 900` rows finish).

## THE CHECK A READER CANNOT DO
none (beyond inspecting the remaining tail of `per_unit_rows` cut off by truncation of the pasted excerpt).

## experiment_10140_v853_twenty_benchmark_regime_synthesis.evidence.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim is visible because the JSON artifact is truncated mid-object inside its first alphabetically sorted top-level key (`certification`), where every visible panel is marked descriptive-only and non-gating.

## WHAT IS MISSING
The artifact is cut off inside `certification[2]` (`benchmark: "qa"`), `panels.scrc_test300_summary_2512_12844.arms.kan_tsl_energy["0.4"]`, immediately after `"risk_violation": false,`. The visible fields (`certification`, `benchmark`, `methods`, `panels`, `crc_feasibility_phase_2606_29054`, `scrc_test300_summary_2512_12844`, `cells`, `calibration`, `arms`, `affects_gate`, `descriptive_only`, `certification_claimed`, `target_certificate_claimed`) all carry `"affects_gate": false` and `"descriptive_only": true` (where not cut off). Missing due to truncation are: (1) the remainder of the `qa` `scrc_test300_summary_2512_12844` panel (remaining arms such as `legacy_raw_energy`, `localized_contrastive_energy`, `prevalence`, `probability_length_rich`, `svgp_kan_energy`, plus `kan_tsl_energy["0.4"].sealed_cal150` and panel-level `target_certificate_claimed`/`descriptive_only` flags) and any further `certification` entries; and (2) all top-level keys alphabetically after `certification`, including the actual headline verdict, comparative claim, gate outcome / `gate_check_summary`, and any primary result tables or per-unit rows.

## THE CHECK A READER CANNOT DO
What headline claim or gate decision (pass, fail, or blocked) did this run actually make, and do the truncated top-level sections contain per-unit rows or blocking diagnostics to verify it?

## experiment_10140_v853_twenty_benchmark_regime_synthesis.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim and overall verdict are absent because the JSON is truncated mid-way through `combined_rich_meta_summary`, leaving only partial sub-results (`cgm_meta_summary.pooled` reports positive pooled AUROC and Brier contrasts across 9 of 20 benchmarks, while `c2_vs_c3_cost_integration_summary` explicitly makes no speedup or gate claim).

## WHAT IS MISSING
The artifact is cut off mid-token inside `combined_rich_meta_summary.cells` (on the `"codeagent"` entry immediately after `"replacement": true,`), so all remaining content is missing:
- The rest of `combined_rich_meta_summary`: the last 5 benchmark cells (`ai2science`, `ragtruth`, `ragtruth_summary`, `ragtruth_qa`, `mmlu`) and its `pooled` summary.
- Every top-level key alphabetically after `combined_rich_meta_summary` (the keys that ARE present run alphabetically from `MODEL_SPECS`, `aggregation_only`, `authenticated_audit_references`, `authenticated_causal_and_cost_references`, `authenticated_summary_sidecar_references`, `authenticated_synthesis_references`, `authenticated_v851_reference`, `authenticated_v853_runtime_references`, `benchmark_count`, `c2_dataset_families`, `c2_dataset_family_count`, `c2_vs_c3_cost_integration_summary`, and `cgm_meta_summary` to the truncated `combined_rich_meta_summary`). Consequently, the artifact is missing any overall verdict/status field, `gate_check_summary` (or equivalent gate/blocker diagnostic), the primary/regime synthesis headline claim, and any per-benchmark table of separate per-arm (treatment vs. control) AUROC/Brier scores—since the visible `cgm_meta_summary.cells` and `combined_rich_meta_summary.cells` record only paired difference contrasts (`point`, `ci95`, `result`) and `c2_vs_c3_cost_integration_summary` is explicitly non-gating (`"affects_gate": false`, `"local_speedup_claimed": false`).

## THE CHECK A READER CANNOT DO
Did this 20-benchmark synthesis pass, fail, or block its headline gate, and do the truncated fields after `combined_rich_meta_summary` contain the complete per-benchmark/per-arm results or gate-failure diagnostics needed to verify that verdict?

## experiment_10141_v853_musr_cohort_authority.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This is a scaffolding and cohort-authority receipt artifact (`honest_verdict`: `"complete_positive_v853_musr_cohort_authority"`, `forward_passes`: `0`, `MODEL_SPECS`: `[]`) that makes no comparative or detector-efficacy claim, reporting only that a 300-item MuSR cohort was authenticated, sealed, logged in `per_unit_rows`, and passed all checks in `gate_check_summary`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_10142_v853_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This capstone artifact claims only administrative reconciliation of milestone `2026.12.853` (`honest_verdict: "complete_positive_v853_reconciliation"`, `claim_scope: "Administrative reconciliation only. No scientific success is inferred."`) with no comparative scientific or performance claim.

## WHAT IS MISSING
nothing (inspected `claim_scope`, `honest_verdict`, `inference_substrate_class`, `g1`–`g4`, `gate_check_summary.checks`, `gate_check_summary.upstream_blockers`, `health_run`, `authentication_issues`, `identity_issues`, `outcome_rows`, `continuation_decisions`, and the upstream pointer summaries `mmlu_c2_cost_summary`, `mmlu_rust_parity_summary`, `mmlu_science_summary`, and `musr_authority_summary`, all of which explicitly mark `current_measurement: false` and `scientific_success_inferred: false`; note that the JSON snippet is truncated mid-way through `outcome_rows`, but the artifact's non-comparative reconciliation scope, unblocked status, and gate checks are already established).

## THE CHECK A READER CANNOT DO
none
