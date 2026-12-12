# V855 MuSR decision audit

## REQ-V855-MUSR-AUDIT-1
Authenticate Exp10157 and Exp10148 SHA256 seals before reading TEST90.
Create an exclusive durable receipt before one vault read. Retain labels for replay.
Reject changed seals, missing items, duplicate items, and exposed producer records.

### SCENARIO-V855-MUSR-AUDIT-1
Synthetic labels require authenticated seals. A second opening fails. Replay uses retained labels.

## REQ-V855-MUSR-AUDIT-2
Use 90 paired items, 10000 bootstrap draws, and seed 10141.
Compare standalone energy against probability_length_rich. Require positive AUROC and Brier gain intervals for efficacy.
Report combined_rich and symmetric CGM separately. Secondary results cannot change the primary verdict.

### SCENARIO-V855-MUSR-AUDIT-2
Tied scores match rank statistics. Single-class samples are redrawn. Null primary intervals prevent positive verdicts.

## REQ-V855-MUSR-AUDIT-3
Audit frozen CIC, SHIFT-JEV, GeoCA, TECP, CPR, CompCRC, FST-CP, e-CRC, and SLICE policies.
Keep calibration claims separate from TEST diagnostics. Do not fit on TEST labels.

### SCENARIO-V855-MUSR-AUDIT-3
Every frozen mask matches its sealed policy. Empty acceptance sets have no conditional error estimate.

## REQ-V855-MUSR-AUDIT-4
Report all three narrative subtasks, 20 source transfers, and both C2 source priors.
Retain STREAM120 COP, OCIRA, and SHIFT-JEV shadows as non-interfering diagnostics.
Store full item evidence in SHA256 sidecars. Keep primary JSON below 10000000 bytes.

### SCENARIO-V855-MUSR-AUDIT-4
Item rows cover every arm. Rehashed aggregate changes fail cold replay. Sidecar changes fail authentication.

## REQ-V855-MUSR-AUDIT-5
Gate only owned files and tests found through AST import inspection.
Require unit tests, strict types, lint, spec coverage, cold replay, and 100.0 percent owned statement coverage.
Use the unified verifier rule. Clean and info-only reports pass. Warning and critical reports fail.
Run repository health after gates with a 120 second cap. Health never changes efficacy or readiness.

### SCENARIO-V855-MUSR-AUDIT-5
Info-only reports pass with flags and exit code one. Missing duration fails the real adversarial verifier.
The real strict row lint accepts the final schema. Health failures remain separate from gates.

## REQ-V855-MUSR-AUDIT-6
Report exact V855 identity, integer seed 10158, SHA256 checksum, and positive finite float duration.
Initialize phase clocks at runner entry. Flush progress at phase and child boundaries.
Stop measurement within 3300 seconds. Load no model. Generate no tokens. Push no changes.

### SCENARIO-V855-MUSR-AUDIT-6
Tests assert identity, duration shape, checksum, and provenance. Cold replay reads no original evaluator bytes.
