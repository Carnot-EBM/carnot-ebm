# V851 RAGTruth QA prospective energy

This task seals static decisions. TEST180 labels and spans stay closed.

## REQ-V851-STATIC-1
Authenticate Exp10111, Exp10104, Exp10103, and all eighteen retained head authorities.
Bind 600 distinct sources to TRAIN240, CAL180, and TEST180 in sealed order.
Check public IDs before decoding annotations. Never open the evaluator vault.

### SCENARIO-V851-STATIC-1
Reject empty, mixed, duplicate, changed, and TEST annotation requests before file reads.
Decode only requested TRAIN240 or CAL180 records.

## REQ-V851-STATIC-2
Fit ten item heads and five token heads on TRAIN240 only.
Use five disjoint TRAIN folds for item temperatures and candidate thresholds.
Preserve nineteen transfer heads from eighteen authorities without parameter changes.
Retain token_critical_attribution. Add token_rank_gap_attribution from four adjacent top-five rank gaps per pass.
Use arXiv:2612.12950 as scope. Claim no recurrent network or top-twenty attribution study.
Freeze all head parameters and score choices before CAL access.

### SCENARIO-V851-STATIC-2
Check fold separation, exact transfer equality, UTF-8 span alignment, and five token heads.
Check TRAIN-only fitting and the parameter seal before CAL decoding.

## REQ-V851-STATIC-3
Calibrate all risk policies only on Pure-CAL180.
Retain SCoRE, SCOPE, Severity-CTRC, CFC-PAC, CAELUM, SCRC-I, BB-CRC, RBWA-CRC, BCEA, e-CRC, SLICE, and FST-CP.
Retain Betting e-BH, Smoothed-CT, and CiteGuard Span-FDR lanes.
Add CompCRC from arXiv:2611.11114 with item acceptance followed by span screening.
Fix candidate cuts and budget shares before CAL access.
Use disjoint CAL selection and certification sets. Freeze the selected cascade before certification.
Use full-population stage losses and the correction (errors+1)/(n+1).
Use abstention when certification fails. Report static adaptation limits and no deployment guarantee.

### SCENARIO-V851-STATIC-3
Test exact bounds, severity weights, SCoRE normalization, SCOPE feasibility, and all Span-FDR lanes.
Test CompCRC stage separation, additive loss, fixed budgets, certification failure, and abstention.

## REQ-V851-STATIC-4
Seal fitted_heads.json, sealed_test180_predictions.json, and prediction_seal.json with SHA256 references.
Retain policy and token prediction sidecars. Keep primary JSON below ten million bytes.
Cold replay must refit inputs and reject rehashed evidence or summary drift.

### SCENARIO-V851-STATIC-4
Run the CLI outside the checkout with PYTHONPATH unset.
Reject changed heads, predictions, seals, and primary aggregates after checksum updates.

## REQ-V851-STATIC-5
Gate only owned code and existing tests that directly import changed modules.
Require pytest, 100.0 percent owned statement coverage, ruff, format, strict mypy, and spec coverage.
Require cold replay, unified adversarial verification, and strict row consistency.
Run repository health after gates within 300 seconds. Record failures and timeouts.
Health results and timing cannot change gates, verdicts, or scores.

### SCENARIO-V851-STATIC-5
Assert verifier branches clean -1, info 0, warning 1, and critical 2.
Missing checks and incomplete coverage fail readiness. Import helpers from defining modules.

## REQ-V851-STATIC-6
Emit experiment 10112, task exp10112-ragtruth-qa-prospective-energy, milestone 2026.12.851, and integer seed 10112.
Emit SHA256 reproducibility_checksum, current_milestone_only_v1, rows, per_unit_rows, phase clocks, timestamps, and runner identity.
Emit no_model_load, MODEL_SPECS=[], generated_tokens=0, test_label_access_count=0, evaluator_vault_unopened=true, and verifier_is_oracle=false.
Report twenty-nine item heads, ten fitted heads, nineteen transfers, and five token heads.
Flush timestamped phase lines and long-call boundaries. Send heartbeats within sixty seconds.
Stop measurement by 3300 seconds. Leave ops and traceability reconciliation to the conductor.

### SCENARIO-V851-STATIC-6
Assert all required fields, exact identities, checksum, size, coverage, and runner entry.
