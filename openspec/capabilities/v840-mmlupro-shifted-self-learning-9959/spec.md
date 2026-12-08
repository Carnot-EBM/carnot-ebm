# V840 MMLU-Pro causal shifted self-learning (Exp9959)

## Requirements

- REQ-REPORT-9959-1: Authenticate Exp9957 admission and Exp9940 cohort authority,
  their public feature/roster/stream bytes, and Exp9868 PRMBench / Exp9933
  NLI-FEVER fitted heads. Own cohort and decision helpers locally; never import
  Exp9958. Preserve the admitted eight-domain stream order and source transforms.
- REQ-REPORT-9959-2: Predict and durably seal each of twelve thirty-item blocks
  before releasing its labels. Only released TRAIN360 scalar outcomes may enter
  fitting. CAL240 and TEST300 labels remain unopened; report exactly 360 label
  accesses per causal trajectory and test300_label_access_count=0.
- REQ-REPORT-9959-3: Compare both warm-starts using matched residual localized
  energy, probability/length control and KAN-CL heads, plus frozen energy priors.
  Freeze public feature normalization before feedback. Use analytic logistic
  gradients and a released-training logloss rollback guard. KAN-CL uses separate
  per-source cumulative empirical Fisher/activation knot importance and anchors
  (https://arxiv.org/abs/2605.12306); no backbone or theorem claim.
- REQ-REPORT-9959-4: E2E-020 executes independent full/crash/resume OS children,
  requires exit codes 0/73/0, durable pending predictions before the crash, and
  bit-exact complete states and predictions (exit73_recovery_error=0.0).
- REQ-REPORT-9959-5: V840 and V839–V825 shadows cannot mutate the learner. Include
  a deterministic corrupted-miscoverage-feedback OCP diagnostic, inspired by
  Wang, Zecchin and Simeone (https://arxiv.org/abs/2605.20515, May 2026).
  Corrupt the binary miscoverage feedback, never learner labels. Report measured
  trajectories and explicitly disclaim paper reproduction/formal certificates.
- REQ-REPORT-9959-6: Seal stream and blind TEST300 predictions with byte hashes,
  replay every score outside the checkout without decoding labels, and publish
  exact integer experiment_id=9959, task_id=exp9959-mmlupro-shifted-self-learning,
  milestone=2026.12.840, prescribed no-model substrate and reproducibility hash.
  Keep only label_access_count=360 at top level and nest stream_schedule.
- REQ-REPORT-9959-7: Readiness depends only on all owned/importer tests, 100.0%
  owned statement coverage with zero exclusions, ruff, formatting, strict mypy,
  spec coverage, AST import inventory, recovery, cold replay, raw unified
  adversarial verification and strict row lint. Missing/unrun checks fail closed.
  Unified verifier accepts clean (-1, exit0, no flags) and info-only (0, exit1)
  reports; rejects warnings, critical, crashes and timeouts. Record
  gate_policy=current_milestone_only_v1. Repository health runs once afterward
  with a safety timeout and records failures/timeouts without changing gates.
- REQ-REPORT-9959-8: Initialize the execution clock at runner entry. Append
  disjoint monotonic phase spans; never use disk mtime. Flush phase/check/child
  heartbeats at least every 60 seconds, after three-block checkpoints, recovery
  and sealing. End measurement before 3300s; reserve verification/publication
  within the 4800s safety budget. Wall-clock measurements do not gate quality.

## Scenarios and verification

- SCENARIO-REPORT-9959-1: Future-label perturbations cannot change prior sealed
  blocks; withheld-role requests and corrupted checkpoints are rejected.
- SCENARIO-REPORT-9959-2: Analytic gradients agree with finite differences for
  both sources; importance is nonuniform and updated only after release.
- SCENARIO-REPORT-9959-3: Fresh exit73 resume and outside-checkout replay have
  zero prediction difference. Diagnostic shadows retain the learner hash.
- SCENARIO-REPORT-9959-4: Identity and clean/info/warning/critical predicate
  tests execute before canonical JSON publication. Historical health failures
  leave otherwise passing owned readiness unchanged.

Verification: runner-owned qualification, applicable E2E-020 hard-exit protocol,
then bounded `.venv/bin/pytest tests/python -q` repository health.
