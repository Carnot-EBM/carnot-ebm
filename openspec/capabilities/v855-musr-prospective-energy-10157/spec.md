# V855 MuSR static decisions

## REQ-V855-MUSR-STATIC-1
Authenticate retained Exp10146 features and sealed public roles.
Read labels only for TRAIN120 and CAL90. Keep the evaluator vault closed.

### SCENARIO-V855-MUSR-STATIC-1
Reject TEST90 labels before reads. Verify 120 training items and 90 calibration items.

## REQ-V855-MUSR-STATIC-2
Fit eleven TRAIN120 heads with retained five-fold temperatures.
Keep twenty transfer heads unchanged. Preserve the retained fitter seed for numerical parity.
Compare every matching head against authenticated diagnostic Exp10147 evidence within 1e-12.

### SCENARIO-V855-MUSR-STATIC-2
Check all 31 heads and fold separation. Reject head drift and missing arms.

## REQ-V855-MUSR-STATIC-3
Calibrate policies on Pure-CAL90 only.
Add CIC with Clopper-Pearson bounds over TRAIN-fixed candidates.
Use Bonferroni correction before selecting the largest certified threshold.
Abstain when no threshold passes. State unverified sampling assumptions.
Retain SHIFT-JEV, GeoCA, TECP, CPR, CompCRC, FST-CP, e-CRC, and SLICE evidence.

### SCENARIO-V855-MUSR-STATIC-3
Test CIC acceptance, abstention, invalid inputs, and unchanged retained policies.

## REQ-V855-MUSR-STATIC-4
Publish hashed fitted heads and sealed predictions. Keep primary JSON below ten million bytes.
Cold replay must refit and compare evidence. Reject rehashed aggregate and sidecar changes.
Emit exact V855 identity, integer seed 10157, and a SHA256 reproducibility checksum.
Emit positive finite float duration_s, phase spans, timestamps, clock reference, and runner identity.

### SCENARIO-V855-MUSR-STATIC-4
Test publication, cold replay, schema fields, and tamper rejection.
Remove duration_s from a synthetic candidate. Require adversarial verification to reject it.

## REQ-V855-MUSR-STATIC-5
Use current_milestone_only_v1 gates and full owned statement coverage without exclusions.
Inspect direct test imports with AST. Run strict types, lint, spec checks, and strict row lint.
Accept loaded clean and info-only verifier reports. Reject warnings and critical flags.
Run bounded repository health after gates. Record every failure and timeout without changing readiness.
Report null efficacy because TEST90 outcomes remain sealed.

### SCENARIO-V855-MUSR-STATIC-5
Test clean, info, warning, and critical branches. Require info flags with exit code one to pass.
Test missing checks, incomplete coverage, health failures, and the real CLI.

## REQ-V855-MUSR-STATIC-6
Initialize phase timing storage at runner entry.
Flush progress at phase boundaries and before and after subprocess calls.
Use heartbeats within sixty seconds. Stop measurement before 3300 seconds.
Keep V854 code and evidence unchanged. Leave ops reconciliation to the conductor.

### SCENARIO-V855-MUSR-STATIC-6
Exercise CLI launch, verification, and failure paths. Inspect scoped gate and health receipts.
