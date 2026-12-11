# V850 Victris generation 51

## Requirements

### REQ-V850-VICTRIS-1: Find critical decision steps

Extend the unchanged V849 policy. Inspect at most 64 local decision steps.
Combine local surprisal changes with energy changes. Normalize attribution and retain the largest step.
Reject invalid traces. Use a legal minimum-hazard fallback for high attributed risk.
Local scores are feature proxies. They are not language model token probabilities.

### REQ-V850-VICTRIS-2: Calibrate pairwise abstention

Compute bidirectional preference entropy after mapping both orders to the same candidate.
Use normalized binary entropy. Keep at most 512 released preference-error pairs.
Select the largest fixed threshold with linearized loss sum at most minus one.
Abstain without enough data. State exchangeability and fixed score assumptions.
Released tactical errors are preference surrogates. Do not claim human preference accuracy.

### REQ-V850-VICTRIS-3: Control bounded continuous risk

Use generalized risk-adjusted e-values from released losses in [0, 1].
Use E=(n+1)/(1+sum(loss)). Missing labels do not train.
At decision t, spend alpha/(t*(t+1)). Trust only when E reaches the inverse spending level.
This bounds expected cumulative selected harm under per-time exchangeability.
Do not multiply dependent e-values. Do not claim conditional accepted-risk control or arbitrary drift validity.
Keep at most 512 calibration losses. Do not reset the decision counter.

### REQ-V850-VICTRIS-4: Bound escalation costs

Account for compute operations, memory bytes, synchronization, and communication bytes before escalation.
Reject invalid costs and resource overruns. Use fixed resource limits.
Escalation uses a bounded CPU candidate pass. Denied escalation keeps a legal fallback.
The distributed Ising paper supplies external context only. Claim zero local hardware speedup.

### REQ-V850-VICTRIS-5: Preserve history and qualify offline

Authenticate Exp10077 with SHA256 cfa3b243cde8e78f2338e5b0d22f2b713e7782715e73c808804ca867f99055fd.
Keep its 50 generation names and utility rows. Append v51_exp10091.
Fit 51 synthetic Bradley-Terry strengths. Use separate calibration and evaluation seeds.
Label Elo evidence as synthetic. Do not claim arena strength.
Gate timing only on the external 1000 ms reply budget. Report other measured times.
Without arena_sim, emit null, zero heldout matches, and readiness one after all owned checks pass.

### REQ-V850-VICTRIS-6: Publish complete owned evidence

Use current_milestone_only_v1. Gate owned files and existing tests that import them by AST inspection.
Require pytest, ruff, strict mypy, spec coverage, cold replay, artifact checks, and 100.0% owned statement coverage.
Use no coverage exclusions. Accept clean and info-only verifier reports. Reject warning, critical, and inconsistent reports.
Recompute cold work outside the checkout. Reject rehashed changes to work and published reductions.
Keep primary JSON below 10 MB. Hash sidecars. Record all required identity, controller, gate, and clock fields.
Use experiment 10091, seed 10091, task exp10091-victris-critical-token-scope-score-ising, and milestone 2026.12.850.
Run older suites after gates within 300 seconds. Record each failure and timeout. Health never changes readiness.
Flush timestamped progress at phase boundaries and subprocess calls. Emit heartbeats within 60 seconds.
Stop measurement before 3300 seconds. Publish before 4800 seconds.

## Scenarios

- SCENARIO-V850-VICTRIS-1: A concentrated high-risk step forces fallback. Invalid traces fail.
- SCENARIO-V850-VICTRIS-2: Order bias raises entropy. Empty calibration abstains. Released safe pairs allow selection.
- SCENARIO-V850-VICTRIS-3: Continuous losses reduce e-values. Missing labels preserve data. Spending remains bounded.
- SCENARIO-V850-VICTRIS-4: Each resource can deny escalation. Legal fallback remains available.
- SCENARIO-V850-VICTRIS-5: Preserve 50 rows and append generation 51. Offline qualification makes no arena claim.
- SCENARIO-V850-VICTRIS-6: All owned gates pass. Cold tampering fails. Health failures cannot change readiness.

## Sources

- https://arxiv.org/abs/2612.12952: Critical-token attribution from log-probability features.
- https://arxiv.org/abs/2602.13110: Bidirectional entropy and linearized selective calibration.
- https://arxiv.org/abs/2603.24704: Generalized e-values for bounded continuous risk.
- https://arxiv.org/abs/2611.23883: External distributed Ising cost accounting.

## Status

Specified before tests and implementation. The result artifact records executed checks.
