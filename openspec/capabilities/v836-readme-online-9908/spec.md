# V836 causal README online learning (Exp9908)

## REQ-REPORT-9908-AUTH
Authenticate Exp9900, Exp9901, Exp9906, and Exp9894 public bytes and their
referenced feature views. Pin Exp9894 fitted_heads to
`sha256:47a86ffd6068e6c2404f1bc7c1ae544cf7a6fcc552e4b2c6cda33a93aefdbb0e`.
Use local helpers only. Never import the README static producer (9907).
Verify 900 unique items/contexts with TRAIN360, CAL240, TEST300 public roles.
The immutable authority orders STREAM360 by selection order into 12 blocks of 30.

## REQ-REPORT-9908-LEARN
Run frozen_summ_prior, adaptive_localized_energy,
adaptive_probability_length_rich, adaptive_scale_bias,
legacy_1d_adaptive_kan_tsl, and full-vector adaptive_kan_tsl_refit.
Start residuals at zero against the corresponding frozen summarization head.
Freeze scales from public block zero. Seal every block before releasing only
its TRAIN360 scalar labels. Fit cumulative released TRAIN360 labels and accept
only finite candidates with nonincreasing released-training logloss.
This guard is a training diagnostic, not held-out calibration or certification.
Never read CAL240 or TEST300 labels, including in preparation, shadows, or replay.

## REQ-REPORT-9908-RECOVERY
Run fresh subprocesses with exits 0/73/0. Crash after six completed blocks,
with zero-based block 6 predictions durable and feedback pending. Require
identical complete states and exactly 0.0 float64 stream and TEST resume diff.
Checkpoints bind request bytes and are atomically written and fsynced.

## REQ-REPORT-9908-SHADOWS
Compute non-interfering TokenHD (2605.12384), FORETOKEN, SOPO, KAC shadows
and V835 through V825 continuity diagnostics. TokenHD uses cached token span
drift, FORETOKEN uses a bounded betting process under an explicitly conditional
null, SOPO reports length-stratified scores/residuals, and KAC reports pre-block
replay stability. Use earlier blocks for thresholds. Report proxy limitations
and hashes proving learner weights did not change.

## REQ-REPORT-9908-SEAL
Seal 1800 TEST predictions and exported coefficients before evaluation.
Cold replay outside checkout must reconstruct all predictions exactly.
Publish experiment_id integer 9908, task_id exp9908-readme-shifted-self-learning,
milestone 2026.12.836. TEST labels stay unopened until Exp9909; verdict is null.

## REQ-REPORT-9908-GATES
Readiness requires executed owned pytest (including every existing importer),
100 percent statement coverage with no exclusions over module and CLI, ruff,
format, strict mypy, spec coverage, AST isolation, real recovery, cold replay,
adversarial verifier max_severity 0, and strict verdict row consistency.
Gate policy is current_milestone_only_v1. Run repository pytest once after
owned gates with a safety timeout; record failures/timeouts with affects_gate=false.
Record durable UTC boundaries and disjoint monotonic phase spans. Timing is
measurement only. No model loads, generated tokens, or fabricated inference.

## Scenarios
- SCENARIO-REPORT-9908-AUTH: altered pins, malformed features and forbidden roles fail.
- SCENARIO-REPORT-9908-LEARN: analytic gradients and rollback preserve causal priors.
- SCENARIO-REPORT-9908-RECOVERY: fresh hard exit resumes exactly once per release.
- SCENARIO-REPORT-9908-SHADOWS: future labels do not alter earlier diagnostics.
- SCENARIO-REPORT-9908-SEAL: rehashed prediction tampering fails cold replay.
- SCENARIO-REPORT-9908-GATES: missing or failed owned checks block publication;
  repository failures do not change readiness or the scientific null.

Implementation status: implemented; 28 owned tests pass with 100 percent statement
coverage and zero exclusions. All owned gates pass; the canonical artifact retains
their receipts and the separate bounded repository health result.
