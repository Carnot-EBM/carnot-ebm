# V842 Victris FR-11 v43 online calibration and policy control

Milestone: `2026.12.842`; experiment: `9982`;
task: `exp9982-victris-upocp-olcp-cpc-shars`.

## Requirements

- **REQ-VICTRIS-9982-1**: Authenticate the V841 input with SHA-256
  `1ad550a409e1e97e4330f8f95671bdb44f48e674c9c79a356293ccdaee3951e4`.
  Preserve its 42 archive names and utility rows, then append `v43_exp9982`.
- **REQ-VICTRIS-9982-2**: Implement UP-OCP's Jeffreys two-asset recursion:
  lambda=(misses+0.5)/(n+1), radius=max(0,W*(lambda-alpha)/(alpha*(1-alpha))),
  and released-score multiplicative wealth updates. No learning-rate schedule.
- **REQ-VICTRIS-9982-3**: Implement bounded-window covariate-localized weighted
  quantiles at multiple bandwidths, online level updates and exponential expert
  aggregation with a coverage-violation queue. Record expert radii and weights.
  Disclose this finite tactical adaptation's differences from OLCP-Hedge.
- **REQ-VICTRIS-9982-4**: Implement CPC clipped likelihood-ratio distributions
  proportional to min(optimized,beta*reference). Calibrate in ascending beta order
  with logged propensity weights and a worst-case finite-sample correction;
  stop at the first unsafe bound, including non-monotonic safe islands. Default
  to the assumed safe reference if calibration is insufficient. Record bounds,
  probabilities and assumptions; no unconditional deployed-risk claim is valid.
- **REQ-VICTRIS-9982-5**: Accumulate positive squared prefix energy drift, latch
  abstention at the limit, and route through refinement/fallback before extending
  an unsafe prefix. This is a tactical energy proxy, not a neural hallucination
  detector. Update learners only after released feedback; missing labels do not
  become zero. Return legal turns and gate each complete tick at <=1000 ms.
- **REQ-VICTRIS-9982-6**: Fit 43 synthetic Bradley-Terry generations from frozen
  utilities. Use independent calibration/evaluation streams for split-conformal
  future-block Elo intervals. Publish all 43 rows, 903 matchups and seeds. Never
  use generation index as evidence of improvement or coverage as an arena claim.
- **REQ-VICTRIS-9982-7**: All scores use `current_milestone_only_v1`. Require
  owned tests plus AST-discovered importing tests, 100.0% owned statements with
  zero exclusions, ruff, format, strict mypy with direct defining imports, spec
  coverage, cold replay, adversarial verification and strict row lint. Missing
  checks fail. Unified verifier predicate: loaded, not timed out, max severity
  <=0, zero warning/critical counts, info-only flags, exit code 0 or 1.
- **REQ-VICTRIS-9982-8**: Publish exact task identity, target_model provenance,
  MODEL_SPECS=[], inference_substrate_class=no_model_load, verifier_is_oracle=false,
  controller summaries, rows/per_unit_rows, coverage and gate receipts. Authenticate
  sources and replay all deterministic reductions; reject rehashed tampering.
  Record runner-entry append-only monotonic spans for launch, input_load,
  measurement, owned_gates, cold_replay, artifact_gates, health_run, publication;
  include task_timestamps and task_clock_reference. Flush all phase boundaries
  and long-call heartbeats. Measurement ends before 3300s; publication before 4800s.
- **REQ-VICTRIS-9982-9**: Run `.venv/bin/pytest tests/python -q` once after all
  gates, within a total health hard limit <=600s, recording every failure, error
  and timeout. Include applicable E2E-018/021 CLI regression tests as health.
  Health never alters gates or verdicts. Successful offline qualification is
  verdict_class=null, arena_strength_established=false, heldout_matches_played=0.
  Other clocks are measurements, except process safety deadlines.

## Scenarios

- **SCENARIO-VICTRIS-9982-INVALID**: Nonfinite feedback, bad distributions,
  invalid propensities and out-of-order feedback fail without learner mutation.
- **SCENARIO-VICTRIS-9982-VERIFIER**: Clean -1/info 0 pass; warning 1/critical 2
  fail, as do contradictory counts, malformed reports, bad exits and timeouts.
- **SCENARIO-VICTRIS-9982-REPLAY**: A real CLI replay outside the checkout passes;
  changed source, work, identity, controller summary and row reductions fail.
- **SCENARIO-VICTRIS-9982-HEALTH**: Failing/timed-out historical tests cannot
  veto complete owned qualification; a missing or failed owned check does.

## Method provenance and limits

Verified sources: [UP-OCP](https://arxiv.org/abs/2602.03168),
[OLCP](https://arxiv.org/abs/2605.05497),
[CPC](https://arxiv.org/abs/2603.02196) (March 2026 initial submission),
[streaming prefix detection](https://arxiv.org/abs/2601.02170), and
[SHARS](https://arxiv.org/abs/2606.03628). SHARS itself is segment rejection;
the energy-drift combination here is an engineering adaptation. Localized
finite windows, tactical covariates, changing feedback streams and assumed safe
reference policies do not establish the papers' distributional guarantees.

Implementation/verification status is recorded by the experiment's receipts.
Ops and BMAD reconciliation belong to the conductor after this task exits.
