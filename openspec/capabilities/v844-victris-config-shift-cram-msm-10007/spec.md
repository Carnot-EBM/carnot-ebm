# V844 Victris FR-11 generation 45

Milestone: `2026.12.844`; experiment: `10007`;
task: `exp10007-victris-config-shift-cram-msm`.

- **REQ-VICTRIS-10007-1**: Authenticate Exp9995 bytes read-only with SHA256
  `cd2246c1253c8e9b02f1dfe396ff44d60ddadd06fe95b4bc95db04f578539b72`.
  Preserve all 44 names and fixture utility rows. Append `v45_exp10007`.
  Do not change earlier modules, experiments, tests, or shared Python helpers.
- **REQ-VICTRIS-10007-2**: Configuration recalibration compares bounded tactical
  score samples with empirical CDF sup distances. Track runtime, horizon, and
  temperature separately in at most eight released calibration buffers of 32 scores.
  Compute finite-sample 90% quantiles, using 1 for insufficient calibration.
  Ensemble quantiles with inverse-fragility weights `1/(1+CDF_distance)`.
  Raise the ensemble threshold by the worst observed distance, capped at 1.
  Report `max(0,0.9-distance)` as a plug-in diagnostic, never a validity proof.
  These tactical energies approximate the configuration-shift methods in 2608.01460.
- **REQ-VICTRIS-10007-3**: Compare paired solo and peer-conditioned scores for
  the same tactical candidates. Report maximum paired displacement and whether
  task shift is at most 0.05. Tighten the risk ceiling from 0.8 to
  `0.8/(1+displacement)`. Add absolute displacement to candidate risk scores.
  Peer shifts greater than 0.15 trigger the guard even on stationary tasks.
  This is a finite tactical adaptation of 2609.04445, without a coverage claim.
- **REQ-VICTRIS-10007-4**: CRAM performs deterministic recurrent strict energy
  descent among feasible candidates. Each step chooses the first lower-energy
  feasible candidate in canonical order. Cap recurrence at one through eight
  steps and candidates at 64. Never enter an infeasible state. Report the energy
  trace, step count, and pruning count. This is discrete tactical search, without
  learned recurrent weights or neural constraint-satisfaction claims.
- **REQ-VICTRIS-10007-5**: TRACT checks candidate scores and winning actions
  under forced and removed surface endpoint/shout fields. Reject utility updates
  when scores or decisions differ. Perturbations preserve strategic state.
  Include an endpoint-sensitive negative control and a strategic positive control.
  This finite invariance check is inspired by FORCE/REMOVE; it does not prove causality.
- **REQ-VICTRIS-10007-6**: Compose all four controllers before feedback.
  Return legal, bounded tactical plans. Missing feedback changes neither learned
  penalties nor calibration. Released stable feedback updates bounded action-risk
  penalties and configuration buffers. Reject invalid inputs before state updates.
  Gate only the complete external reply budget `max_tick_ms < 1000.0`.
  Report all other timing measurements without latency assertions.
  Simulate all 990 generation pairs with independent calibration/evaluation streams.
  Publish 45 synthetic Bradley-Terry/split-conformal future-block Elo rows.
  These rows do not establish arena strength or monotonic generation improvement.
- **REQ-VICTRIS-10007-7**: Gates use `current_milestone_only_v1`. Require owned
  pytest and every AST importing test, 100% owned statements with zero exclusions,
  ruff, format, strict direct-import mypy, spec coverage, outside-checkout cold
  replay, unified adversarial verification, and strict verdict-row consistency.
  Missing checks fail. Verifier reports must load, have zero warnings/criticals,
  severity at most zero, and only info flags. Clean exit is 0; info-only exit is 1.
- **REQ-VICTRIS-10007-8**: Work and readiness artifacts contain exact identity,
  integer seed 10007, and a SHA256 reproducibility checksum. Final artifacts contain
  target_model, MODEL_SPECS=[], no_model_load, verifier_is_oracle=false, all four
  summaries, rows/per_unit_rows, source hashes, coverage, and check receipts.
  Cold replay recomputes deterministic evidence and reductions; rehashing altered
  work, identity, summaries, or rows must not bypass validation.
  Start the clock at runner entry. Record disjoint append-only monotonic launch,
  input_load, compute, owned_gates, cold_replay, artifact_gates, health_run, and
  publication spans, plus runner_identity, task_timestamps, and task_clock_reference.
  Flush phase boundaries and subprocess heartbeats at intervals under 60 seconds.
  End measurement before 3300 seconds and publication before 4800 seconds.
- **REQ-VICTRIS-10007-9**: Run historical V843 and E2E-018/021 checks, then
  `.venv/bin/pytest tests/python -q` once as post-gate health with a 300-second
  aggregate safety limit. Record commands, logs, passed, failed, timeouts, and
  wall_time_s in health_run with affects_gate=false. Health never affects scores.
  Offline success has ready=1, verdict_class="null", heldout_matches_played=0,
  arena_strength_established=false, and
  honest_verdict="complete_null_victris_v45_config_shift_cram_msm".

## Acceptance scenarios

- **SCENARIO-VICTRIS-10007-SHIFT**: Identical scores have zero shift; runtime,
  horizon, or temperature changes are tracked; shifted distributions expand the
  diagnostic quantile. Peer-only shifts tighten acceptance on unchanged tasks.
- **SCENARIO-VICTRIS-10007-CONTROLS**: Energy never increases during recurrence.
  Illegal candidates stay pruned. Surface artifacts suppress learning; strategic
  changes remain observable. Missing labels do not become zero losses.
- **SCENARIO-VICTRIS-10007-VERIFIER**: Clean severity -1/exit 0 and info-only
  severity 0/exit 1 pass. Warning severity 1 and critical severity 2 fail closed.
- **SCENARIO-VICTRIS-10007-REPLAY**: Real foreign-cwd replay passes authentic
  evidence and rejects rehashed work, source, identity, and reduction tampering.
- **SCENARIO-VICTRIS-10007-HEALTH**: Health starts after all current checks.
  Failures/timeouts remain descriptive. Phase spans cover runner-entry elapsed time.

References: research-references.md V844 scan; arXiv:2608.01460 and 2609.04445;
Hugging Face Papers CRAM; OpenReview FORCE/REMOVE/TRACT (Zollicoffer et al.).
Implementation: `python/carnot/reporting/victris_config_shift_cram_msm_10007.py`;
runner: `scripts/experiments/experiment_10007_v844_victris_config_shift_cram_msm.py`;
tests: `tests/python/test_v844_victris_config_shift_cram_msm_10007.py`.
Qualification evidence: `results/experiment_10007_v844_victris_config_shift_cram_msm.json`.
The runner publishes this evidence only after all owned gates pass.
