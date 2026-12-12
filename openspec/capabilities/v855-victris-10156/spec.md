# V855 Victris generation 56

## REQ-V855-VICTRIS-1: CIC local risk guard

Use released losses to set a deterministic selective action threshold.
Reject missing calibration and invalid scores.
State that this proxy has no formal CIC guarantee.

### SCENARIO-V855-VICTRIS-1

Cold history rejects acceptance. Released low losses permit low risk actions.
Missing labels change no state. Invalid labels fail before state changes.

## REQ-V855-VICTRIS-2: KAN retention proxy

Compare fixed earlier losses with recent losses in each local feature bin.
Reject adaptation when recent loss exceeds earlier loss by more than 0.125.
Store at most 512 released records. Do not claim spline training.

### SCENARIO-V855-VICTRIS-2

A shifted bin with rising loss rejects adaptation. Stable bins retain acceptance.
Missing labels leave memory unchanged.

## REQ-V855-VICTRIS-3: Thermodynamic decoupling proxy

Compare normalized local action entropy with energy risk.
Reject gaps above 0.25. State that entropy cannot certify accuracy.

### SCENARIO-V855-VICTRIS-3

Equal entropy can produce different decisions when energy risk changes.
Invalid inputs fail closed.

## REQ-V855-VICTRIS-4: Equilibrium compute proxy

Use deterministic operation counts and residuals to bound a local energy scan.
Require at most 64 candidates and residual at most 0.25.
Attach all four guards to legal actions and preserve matched feedback ownership.
Do not claim thermodynamic hardware gains.

### SCENARIO-V855-VICTRIS-4

Reject excessive operation counts and unsettled residuals.
A fallback stays legal and binds feedback to the action that ran.

## REQ-V855-VICTRIS-5: Current task qualification

Gate only owned code and existing tests that import owned modules.
Require complete checks and 100.0 percent owned statement coverage without exclusions.
Accept clean and info-only verifier reports with consistent counts and exit codes.
Reject warning and critical reports. Reject artifacts with missing duration_s.
Require strict row lint and strict owned type checks.
Use only the external 1000 ms reply budget as a timing gate.
Run older suites after gates with a total 120 second safety limit.
Record every health failure and timeout. Health results never affect readiness.
Publish a primary JSON smaller than 10 MB. Hash evidence sidecars with SHA256.
Initialize phase timings at runner entry. Flush progress before and after child calls.
Stop measurement within 3300 seconds. Stop the runner within 4800 seconds.

### SCENARIO-V855-VICTRIS-5

All owned gates pass before health runs. Failed health leaves readiness unchanged.
Missing checks, missing duration, or incomplete coverage fail closed.
Publish exact task identity, integer seed, SHA256 checksum, and positive finite float duration.
Publish clock, phase, runner, model, row, and gate receipts.

## REQ-V855-VICTRIS-6: Honest generation history

Authenticate V55 input with SHA256 before reading historical utility rows.
Preserve versions v1_exp9258 through v55_exp10144 and append v56_exp10156.
Calibrate synthetic Elo with separate calibration and evaluation seeds for 56 generations.
Recompute deterministic work during cold replay. Reject rehashed changed work and changed rows.
When arena_sim is absent, publish verdict_class null and heldout_matches_played zero.
Declare no model load, no generated tokens, and verifier_is_oracle false.

### SCENARIO-V855-VICTRIS-6

The archive has 56 unique generations and 1540 matchups.
Cold replay reproduces the checksum and rejects altered summaries.
Absent arena_sim leaves arena strength unproved and the result null.

## Implementation state

Owned unit tests pass with 100.0 percent statement coverage.
The runner records final qualification in its result artifact.
