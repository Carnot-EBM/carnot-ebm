# V850 RAGTruth Summary prospective energy

This task seals static predictions. TEST180 labels and spans remain closed.

## REQ-V850-SUMM-STATIC-1
Authenticate Exp10097, Exp10090, Exp10089, and all seventeen retained head authorities.
Bind 510 distinct sources to TRAIN180, CAL150, and TEST180 in sealed order.
Check each public ID before decoding source annotations. Never open the evaluator vault.

### SCENARIO-V850-SUMM-STATIC-1
Reject empty, mixed, duplicate, changed, and TEST annotation requests before file reads.
Decode only the requested TRAIN180 or CAL150 public records.

## REQ-V850-SUMM-STATIC-2
Fit ten item heads and four token heads on TRAIN180 only.
Use five disjoint TRAIN folds for item temperature selection.
Preserve eighteen transfer heads from seventeen authorities without parameter changes.
Include acl_touckan_transfer and summ_localized_transfer.
Fit token_critical_attribution with log-probability, entropy, margin, and energy change proxies.
Use arXiv:2612.12952 as scope. Do not claim recurrent, SHAP, or LIME attribution.
Freeze all head parameters and score choices before CAL access.

### SCENARIO-V850-SUMM-STATIC-2
Check fold separation, exact transfer equality, UTF-8 span alignment, and the four token heads.
Check TRAIN-only fitting and the parameter seal before CAL decoding.

## REQ-V850-SUMM-STATIC-3
Calibrate only on Pure-CAL150. Retain all V849 risk and localization lanes.
Include severity CTRC, CFC-PAC, CAELUM, SCRC-I, BB-CRC, RBWA-CRC, BCEA, and Betting e-CRC.
Include Kotte floors, SLICE, FST-CP, Betting e-BH, Smoothed-CT, and CiteGuard.
Severity loss is zero for clean answers, one for Subtle errors, and two for Evident errors.
Add SCoRE generalized risk e-values with bounded severity loss and e-BH decisions.
Add SCOPE linearized judge error calibration with the finite-sample minus-one correction.
SCOPE uses fixed binary entropy as a proxy. No bidirectional preference prompts were collected.
Retain each formula, score rule, role, citation, and limitation in the policy manifest.
Do not claim exchangeability, deployment certificates, or TEST efficacy.

### SCENARIO-V850-SUMM-STATIC-3
Test exact bounds, severity weights, SCoRE normalization, and SCOPE feasibility.
Test empty selections, all three BCEA actions, seeded ties, and all three Span-FDR lanes.

## REQ-V850-SUMM-STATIC-4
Seal fitted heads, TEST item predictions, TEST token predictions, and policies with SHA256 sidecars.
Keep primary JSON strictly below ten million bytes.
Cold replay must refit authenticated inputs and reject rehashed evidence or summary drift.

### SCENARIO-V850-SUMM-STATIC-4
Run the real CLI outside the checkout with PYTHONPATH unset.
Reject changed heads, predictions, seals, and primary aggregates after checksum updates.

## REQ-V850-SUMM-STATIC-5
Gate only owned code and existing tests that directly import changed modules.
Require pytest, 100.0 percent owned statement coverage, ruff, format, strict mypy, and spec coverage.
Require cold replay, unified adversarial verification, and strict row consistency.
Run bounded repository health after gates. Record every failure and timeout.
Health results and measured timing cannot change verdicts or readiness scores.

### SCENARIO-V850-SUMM-STATIC-5
Assert verifier severity branches clean -1, info 0, warning 1, and critical 2.
Missing checks and incomplete coverage fail readiness. Import helpers from their defining modules.

## REQ-V850-SUMM-STATIC-6
Emit experiment 10098, task exp10098-ragtruth-summary-prospective-energy, milestone 2026.12.850, and integer seed 10098.
Emit SHA256 reproducibility_checksum, current_milestone_only_v1, rows, per_unit_rows, clocks, timestamps, and runner identity.
Emit no_model_load, MODEL_SPECS=[], generated_tokens=0, test_label_access_count=0, evaluator_vault_unopened=true, and verifier_is_oracle=false.
Flush timestamped progress at every phase and each long call. Heartbeats occur within sixty seconds.
Stop measurement by 3300 seconds. Leave ops reconciliation to the conductor.

### SCENARIO-V850-SUMM-STATIC-6
Assert all required fields, twenty-eight item arms, four token arms, and seventeen authorities.
Assert primary size, checksum, measured phase continuity, and real runner entry.
