# V837 causal tool-output online learning (Exp9921)

## Requirements

- **REQ-REPORT-9921-AUTH**: Authenticate Exp9913 retained Exp9907 README
  fitted_heads.json, SHA256 8e583156709f5f104f2e90354b357bb45a1c759325552a04980f7152c2a3ae55,
  Exp9919 public features and Exp9914 cohort protocol. Validate 900 unique contexts
  and SWE instance IDs, roles TRAIN360/CAL240/TEST300, and 12 ordered blocks of 30.
  Read only requested TRAIN360 scalar labels after a durable prediction seal;
  never decode CAL240/TEST300 labels, spans, or taxonomy.
- **REQ-REPORT-9921-LEARN**: Run frozen_readme_prior, adaptive_localized_energy,
  adaptive_probability_length_rich, adaptive_kan_tsl_refit, adaptive_kan_cl_refit,
  adaptive_scale_bias, and legacy_1d_adaptive_kan_tsl. Use corresponding README
  offsets and first public block scales; predict before feedback. Use cumulative
  released TRAIN feedback and a released-training logloss rollback guard.
- **REQ-REPORT-9921-KANCL**: Refit the full localized projection and cubic spline.
  For KAN-CL, retain per-knot empirical Fisher and activation mass, normalize their
  sum into importance, and penalize coefficient departure from the previous
  released-block anchor. Update importance only after the current block release.
  Check analytic gradients against finite differences with nonzero importance.
  This is a cached-feature adaptation of https://arxiv.org/abs/2605.12306;
  no CNN backbone or exact paper benchmark reproduction is claimed.
- **REQ-REPORT-9921-RECOVERY**: E2E-020 uses three fresh child processes with
  exits 0/73/0. Hard-exit after block seven prediction seal and before its feedback.
  Require bit-exact complete checkpoint state and all STREAM360/TEST300 predictions.
- **REQ-REPORT-9921-SHADOWS**: Carry V836 through V825 diagnostics and add V837
  DS-CP (2510.05566), BCEA (2606.16667), confidence-weighted conformal calibration
  (OpenReview/UncertaiNLP 2026), and KAN-CL (2605.12306). Use only prior feedback
  for current decisions. Measure exact zero interference by replaying all active
  predictions and comparing whole state hashes. Diagnostics confer no coverage
  guarantee, acquire no new evidence, and never influence primary updates.
- **REQ-REPORT-9921-SEAL**: SHA256 seal 2100 post-stream TEST predictions before
  Exp9922. Export coefficients and all block heads for outside-checkout cold replay.
  Assert exact integer experiment_id 9921, milestone 2026.12.837, and task_id
  exp9921-tool-shifted-self-learning in owned tests before canonical publication.
  A qualified pre-TEST result has verdict_class null and makes no efficacy claim.
- **REQ-REPORT-9921-GATES**: current_milestone_only_v1 gates owned code and any
  existing importing tests. Require real nonempty owned tests, 100.0% statements,
  zero exclusions, ruff, format, strict mypy, spec references, AST import isolation
  (Exp9920 has zero downstream importers), cold replay, adversarial max_severity=0,
  and strict verdict-row lint. Fail closed on absent or failed checks. Run the full
  tests/python suite once afterward with a process safety cap; record all failures
  and timeouts in health_run with affects_gate=false. Timing never gates outcomes.
  Persist task-local UTC/monotonic timestamps and disjoint phase spans, report CPU
  cached-feature work with no model loads or generated tokens, and pin GGUF
  provenance 7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169.
  The local verifier check may adjudicate only the exact stream_items/count
  TAUTOLOGY classification gap after independent authenticated item, prediction,
  outcome-scope, and release-event reductions. Preserve the untouched raw report;
  unknown findings and failed count proofs remain gate failures.

## Scenarios

SCENARIO-REPORT-9921-AUTH, SCENARIO-REPORT-9921-LEARN,
SCENARIO-REPORT-9921-RECOVERY, SCENARIO-REPORT-9921-SHADOWS,
SCENARIO-REPORT-9921-SEAL, and SCENARIO-REPORT-9921-GATES are verified in
`tests/python/test_v837_tool_shifted_self_learning_9921.py`.

## Implementation status

Owned spec and tests precede implementation; completion evidence is the qualified
results/experiment_9921_v837_tool_shifted_self_learning.json and its hashed sidecars.
Ops and BMAD reconciliation belong to the conductor, per the task instruction.
