# MuSR prospective decisions

## REQ-V854-MUSR-PROSP-1
Authenticate Exp10146 features and Exp10141 public roles with fixed SHA256 pins.
Decode source keys for TRAIN120 and CAL90 only. Never open the evaluator vault.

### SCENARIO-V854-MUSR-PROSP-1
Reject TEST90 annotation requests before source reads. Reject changed input bytes.

## REQ-V854-MUSR-PROSP-2
Fit eleven heads on TRAIN120. Use five folds for temperature selection.
Apply twenty retained source heads without fitting or changing their parameters.
Freeze score transforms and candidate thresholds before CAL90 key access.

### SCENARIO-V854-MUSR-PROSP-2
Check all 31 arms. Check fold separation and retained head equality.

## REQ-V854-MUSR-PROSP-3
Calibrate all policies on Pure-CAL90. Preserve each policy's loss scope.
Use Learn-then-Test binomial bounds for SHIFT-JEV abstention.
Use disjoint selection and certification data for CompCRC.
Report GeoCA, TECP, and CPR as frozen-feature adaptations.
Report SCoRE, SCOPE, SCRC-I, BB-CRC, BCEA, Betting e-CRC, SLICE, and FST-CP evidence.
Do not claim deployment guarantees or TEST efficacy.

### SCENARIO-V854-MUSR-PROSP-3
Check calibration support, fixed threshold sources, safe abstention, and missing paper inputs.

## REQ-V854-MUSR-PROSP-4
Seal fitted heads and label-free predictions with SHA256 digests.
Cold replay must refit and compare evidence. Keep the primary below ten million bytes.

### SCENARIO-V854-MUSR-PROSP-4
Reject changed sidecars and changed aggregates, including rehashed changes.

## REQ-V854-MUSR-PROSP-5
Use current_milestone_only_v1 gates. Require complete owned statement coverage without exclusions.
Inspect imports with AST. Run strict types, lint, spec checks, verifier, and row checks.
Accept loaded clean and info-only verifier reports. Reject warnings and critical reports.
Record bounded repository health after gates. Health never changes readiness.
Flush progress at phase boundaries and during long calls. Report clocks without timing gates.

### SCENARIO-V854-MUSR-PROSP-5
Check exact task identity and integer seed. Check every verifier severity branch.
Run the CLI, strict row lint, cold replay, and the owned test suite.
