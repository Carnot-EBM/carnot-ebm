# V843 Victris FR-11 generation 44

Milestone: `2026.12.843`; experiment: `9995`;
task: `exp9995-victris-pace-caci-cpv-smooth`.

- **REQ-VICTRIS-9995-1**: Authenticate Exp9982 read-only with SHA-256
  `84bdca9432ca77f743f234f53cba561db42841a15ee0a0c28556072e17d34c95`.
  Preserve its 43 version names and utility rows, append `v44_exp9995`.
- **REQ-VICTRIS-9995-2**: PACE computes diagonal relative Mahalanobis distance
  max(0, sum((x-mu)^2/variance)-sum((x-background_mu)^2/background_variance)).
  Set the step size before feedback to base*(1+shift/(1+shift)); validate finite
  features and positive variances. This bounded tactical adaptation uses fixed
  reference moments, not neural representations or a reproduction of paper proofs.
- **REQ-VICTRIS-9995-3**: Cost-aware ACI updates level by
  clip(level+step*(target-severity*miss),0.01,0.99), with normalized severity in
  [0,1]. Severe misses reduce the level more; missing feedback changes nothing.
- **REQ-VICTRIS-9995-4**: CPV learns a fixed threshold grid from an independent
  training split, then tests whole-trajectory contamination indicators on held-out
  calibration trajectories. A trajectory is contaminated if any accepted step
  fails. Report (sum(loss)+1)/(n+1) CRC and Hoeffding p=exp(-2*n*max(0,
  target-mean(loss))^2); select the largest threshold passing both CRC and
  Bonferroni Learn-then-Test at delta/grid_size. Abstain if none passes. Calibration
  is released feedback only. IID trajectories, bounded loss, independent training
  and calibration are assumptions, not established arena guarantees.
- **REQ-VICTRIS-9995-5**: Smoothed CT uses p=(greater+u*(equal+1))/(n+1), where
  a SHA-256 seed/key fraction u in (0,1) is shared within a tie block. Empty
  calibration is conservatively p=1. Determinism is replayable; a hash fraction
  alone does not prove randomized p-value validity or FDR control under drift.
- **REQ-VICTRIS-9995-6**: Compose all four controls into legal tactical decisions
  before released feedback. Missing labels do not become zeros. Gate only the
  external complete reply budget <=1000 ms; report all other wall times.
  Fit 44-generation synthetic Bradley-Terry/split-conformal Elo with separate
  calibration/evaluation streams, all 946 matchups and 44 interval rows. State
  that these are synthetic future-block intervals, not arena Elo.
- **REQ-VICTRIS-9995-7**: Readiness uses current_milestone_only_v1: owned tests,
  AST importing tests, 100% owned statements without exclusions, ruff, format,
  strict direct-import mypy, spec coverage, cold replay, adversarial and row lint.
  Missing checks fail. Unified verifier predicate requires no timeout, loaded,
  severity <=0, zero warnings/criticals, info-only flags, exit 0 or 1.
- **REQ-VICTRIS-9995-8**: Publish exact identity, integer random_seed=9995 and
  sha256-prefixed reproducibility_checksum on work, candidate and final artifacts;
  target_model, MODEL_SPECS=[], no_model_load, verifier_is_oracle=false, controller
  summaries, rows/per_unit_rows and receipts. Recompute deterministic work and
  published reductions on cold replay; reject source changes and rehashed tampering.
  Record disjoint append-only monotonic launch/input_load/compute/owned_gates/
  cold_replay/artifact_gates/health_run/publication spans, runner_identity,
  task_timestamps and task_clock_reference. Flush boundaries and long-call
  heartbeats. End measurement before 3300 s and publication before 4800 s.
- **REQ-VICTRIS-9995-9**: After every gating check, run the complete Python suite
  once and E2E-018/021 tests as repository health with a total limit <=600 s.
  Record commands, logs, every failure/error and timeout in health_run; these
  never change readiness or verdict. Offline technical success is verdict_class
  null, ready=1, heldout_matches_played=0 and arena_strength_established=false.

References: research-references.md V843 scan, PACE (Liu/Wu), arXiv:2605.24463,
Certified Process Verification (trajectory LTT/CRC), arXiv:2611.27315. These are
finite arithmetic tactical adaptations with the boundaries stated above.
