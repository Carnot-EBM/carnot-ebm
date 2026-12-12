# V851 QA delayed learning

## Requirements

### REQ-V851-ONLINE-1
Authenticate Exp10111, Exp10104, Exp10098, and Exp9825 with SHA256.
Pin the Summary head to sha256:9137450ddc0e60b9b879c2278005ab8c3943c3580c4634b144054b8774fc9731.
Use public QA features and released TRAIN240 labels only.
Never decode TEST180 labels or open the evaluator vault.
Keep Summary C2 and HaluEval QA C0 priors separate.
Report the archived C0 versus C2 zero-shift context.

### REQ-V851-ONLINE-2
Seal each block before feedback. Use eight delayed blocks of 30 items.
Compare frozen, spline-refit, KAN-CL, and matched probability arms for both priors.
Use knot importance, coefficient anchors, and plasticity masks for KAN-CL.
Report prequential losses. Keep heldout efficacy unmeasured.

### REQ-V851-ONLINE-3
Run CompCRC, retrieval coverage, rank-gap, CA-OCRC, SCoRE, SCOPE, and PACE shadows.
Identify retrieval coverage with 2610.22615 and rank gaps with 2612.12950.
Use earlier released blocks for risk controls.
Mark all shadows as diagnostic proxies without formal guarantees.
Require zero prediction differences with shadows enabled and disabled.

### REQ-V851-ONLINE-4
Use real subprocess exit codes 0, 73, and 0 for E2E-020.
Save pending block predictions before exit 73.
Resume without duplicate releases. Require identical complete states and zero probability differences.

### REQ-V851-ONLINE-5
Seal TEST180 probabilities with hashed public inputs and learned heads.
Replay outside the checkout without training or evaluator labels.
Reject changed code, inputs, predictions, and checksums.
Keep the primary JSON below 10 MB. Put large evidence in hashed sidecars.

### REQ-V851-ONLINE-6
Use current_milestone_only_v1 gates and AST consumer checks.
Require all owned statements covered, without exclusions.
Require strict types, lint, format, spec checks, verifier checks, and row checks.
Test one verifier function for severities -1, 0, 1, and 2.
Record bounded repository health after gates. Health never changes readiness.
Publish null with seed 10113 and exact experiment, task, and milestone identity.
Include rows, per-unit rows, clocks, phase timings, runner identity, and SHA256 checksum.
Declare no model load, no generated tokens, and no oracle verifier.
Flush timestamps at each phase and block. Keep child heartbeats within 60 seconds.
Stop measurement within 3300 seconds. Treat timing as a measurement only.

## Scenarios

- SCENARIO-V851-ONLINE-1: Reject changed authority and forbidden label roles.
- SCENARIO-V851-ONLINE-2: Each block seal uses earlier labels only.
- SCENARIO-V851-ONLINE-3: Shadows leave learner state and probabilities unchanged.
- SCENARIO-V851-ONLINE-4: A real exit 73 resumes to identical state bytes.
- SCENARIO-V851-ONLINE-5: Cold replay matches seals and rejects changed evidence.
- SCENARIO-V851-ONLINE-6: Missing checks fail readiness. Health failures do not.

## Implementation status

The owned module, CLI, and tests implement this contract.
The result artifact records measured gates, coverage, recovery, and repository health.
