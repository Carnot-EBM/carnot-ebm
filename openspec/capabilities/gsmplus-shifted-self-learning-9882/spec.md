# GSM-Plus shifted self-learning (Exp9882)

## REQ-REPORT-9882-AUTH — isolated authenticated public inputs
Authenticate Exp9874/9875/9880 and retained Exp9868 heads, including SHA256
56beb38035c0ed65e823648251adc744283f1b1eb7800f1d28ffad793d61df24.
Own cohort validation, decision mapping and restricted scalar label reading.
Never import Exp9881 or another milestone implementation. Validate 900 unique
seed families, TRAIN450/CAL150/TEST300 roles, feature identities and the exact
15 length-ordered blocks of 30. TEST300 labels remain unread with count zero.

## REQ-REPORT-9882-LEARN — delayed causal six-arm learning
Start adaptive_localized_energy, adaptive_probability_length_rich,
adaptive_kan_tsl_refit, legacy_1d_adaptive_kan_tsl, adaptive_scale_bias,
and frozen_prmbench_prior at their corresponding frozen PRMBench offsets.
Fit scales on the first public block only; use cumulative released STREAM450
feedback for regularized logistic updates. Full-vector KAN refits its feature
projection and cubic spline jointly; legacy KAN only adjusts the scalar prior.
CAL150 logloss accepts or rolls back candidates, never fits their coefficients.
Seal all six arms for a complete block before feedback is decoded.

## REQ-REPORT-9882-RECOVERY — actual E2E-020 exit73
Execute fresh uninterrupted/crashing/resuming subprocesses with exit codes
0/73/0. Crash after sealing block eight and before its release. Authenticate
checkpoint and request, reject invalid phase or TEST access, and require exact
whole-state equality plus max_abs_resume_diff == 0.0.

## REQ-REPORT-9882-SHADOWS — non-interfering diagnostics
Record causal descriptive proxies for CCT 2609.10737 unlabeled-pair calibration
transfer, Conformal Thinking 2602.03814 dual thresholds, ORCA 2604.01170 online
calibration, CSPO OpenReview 2026 adaptive clipping, PACR step slope, and carried
V833–V825 tracks including CA-OCRC, BayesianPRM, OCS, e-Closure, CAEA and LACI
2611.37953. Export formulas, prior support and all 15 traces. Shadows cannot
change predictions, updates or learner state and claim no theorem reproduction.

## REQ-REPORT-9882-SEAL — blinded replay and exact identity
Seal 1800 TEST300 predictions and fitted heads with SHA256 before any TEST
label access. Cold replay outside the checkout reauthenticates input references,
recomputes all stream and TEST predictions and rejects rehashed tampering.
Artifact identity must be integer experiment_id 9882, milestone 2026.12.834,
and task_id exp9882-gsmplus-shifted-self-learning. No model load or generation.
Stream metrics are descriptive; blinded TEST cannot establish generalization.

## REQ-REPORT-9882-GATES — current milestone checks only
Use gate_policy current_milestone_only_v1. Missing or failed owned checks fail
closed: owned tests and actual consumers, 100.0% statements with zero exclusions,
ruff, format, strict mypy, spec coverage, AST importer isolation, cold replay,
adversarial max_severity zero and strict row consistency. Measured duration is
never a quality gate. Run the full Python suite once after gates with a safety
cap and record every observed failure and timeout in health_run, affects_gate=false.
Publish the canonical artifact only after all owned checks, with receipts,
coverage evidence, provenance, phase timings and all requested schema fields.

## Scenarios
- SCENARIO-REPORT-9882-AUTH: reject identity/feature/role drift and forbidden labels.
- SCENARIO-REPORT-9882-LEARN: exact initial priors, analytic gradients, causal rollback.
- SCENARIO-REPORT-9882-RECOVERY: durable pending seal, real hard exit and exact resume.
- SCENARIO-REPORT-9882-SHADOWS: future outcomes cannot enter earlier monitors.
- SCENARIO-REPORT-9882-SEAL: exported heads replay and tampered predictions fail.
- SCENARIO-REPORT-9882-GATES: missing checks/coverage fail; historical health cannot gate.
