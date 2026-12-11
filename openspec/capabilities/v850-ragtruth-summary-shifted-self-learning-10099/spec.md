# V850 Summary delayed learning

## Requirements

### REQ-V850-SUMM-ONLINE-1
Authenticate Exp10097, Exp10090, Exp10084, and Exp9894 by SHA256.
Use only public Summary features and released TRAIN180 annotations.
Never decode TEST180 annotations or open the evaluator vault.
Keep the Data2txt C2 and HaluEval Summary C0 priors separate.

### REQ-V850-SUMM-ONLINE-2
Seal each block before label release. Use six blocks of 30 items.
Compare frozen, probability, length, spline_refit, and KAN-CL arms for each prior.
Use knot importance, coefficient anchoring, and plasticity masks for KAN-CL.
Report prequential losses. Do not claim heldout gains.

### REQ-V850-SUMM-ONLINE-3
Run SCoRE, SCOPE, Severity-CTRC, CFC-PAC, CAELUM, SCRC-I, CSA, and PACE diagnostic shadows.
Keep each shadow causal. Mark proxy limits and avoid formal guarantee claims.
Require exact zero prediction differences with shadows enabled and disabled.

### REQ-V850-SUMM-ONLINE-4
Use real subprocess exits 0, 73, and 0 for E2E-020.
Save pending block predictions before exit 73. Resume without duplicate releases.
Require identical complete states and exact zero probability differences.

### REQ-V850-SUMM-ONLINE-5
Seal prospective TEST180 predictions with hashed public inputs and learned heads.
Replay from outside the checkout without reading training or evaluator annotations.
Reject changed code, inputs, predictions, and checksums.

### REQ-V850-SUMM-ONLINE-6
Use current_milestone_only_v1 gates and AST consumer inspection.
Require full owned statement coverage with no exclusions.
Require strict types, lint, format, spec checks, replay, verifier, and row checks.
Use one verifier function for severities -1, 0, 1, and 2.
Record a bounded health run after gates. Health never changes readiness.
Publish null with seed 10099, exact identity, clocks, rows, and hashed sidecars.
Keep primary JSON below 10 MB. Report timing without timing assertions.
Flush each phase and each block. Keep subprocess heartbeats below 60 seconds.

## Scenarios

- SCENARIO-V850-SUMM-ONLINE-1: Reject changed authority and unauthorized annotation roles.
- SCENARIO-V850-SUMM-ONLINE-2: Each seal contains only earlier block support.
- SCENARIO-V850-SUMM-ONLINE-3: Shadows leave the learner state unchanged.
- SCENARIO-V850-SUMM-ONLINE-4: A real exit 73 resumes to identical state bytes.
- SCENARIO-V850-SUMM-ONLINE-5: Outside-checkout replay matches sealed probabilities.
- SCENARIO-V850-SUMM-ONLINE-6: Missing checks fail readiness. Health failures do not.

## Implementation status

Implemented in the owned module, CLI, and tests.
The runner records final gate results and bounded health results in the primary artifact.
