# V842 unconditional capstone reconciliation

## Requirements

- REQ-REPORT-9992-AUTHORITY: Seal thirteen upstream producer artifacts and the
  fourteenth self reduction with SHA256. Assert exact integer experiment IDs
  9979–9992, exact task IDs and milestone `2026.12.842` on every row. Report
  identity_issues and authentication_issues. Preserve V789–V841 (53 milestones)
  read-only; accept rollover paths only with identical hashes.
- REQ-REPORT-9992-OUTCOMES: Reconcile every slot regardless of producer verdict.
  Preserve scientific nulls and disqualifications on their rows. A clean
  administrative reconciliation may be positive even when a producer is
  scientifically null or disqualified. External blocks and missing producers
  make reconciliation blocked, never partial. Invalid identity or bytes
  disqualify reconciliation. Administrative readiness never implies efficacy.
- REQ-REPORT-9992-SCIENCE: Recompute stable G1–G4 with publication_gate.py --json.
  Integrate Exp9981 L_pad=1024 runtime qualification and Exp9989 twelve-benchmark
  Mycelium synthesis (N=3500), including the grounded long-form k=3 (N=900)
  subgroup, pooled contrasts, regime strata, dependency caveats and leave-one-out
  sensitivity. Keep observed counts distinct from intentions. Retain cohort,
  shards, ACL science, learning, costs, Rust parity and Victris evidence in
  hashed sidecars. Freeze explicit V843 reopening conditions.
- REQ-REPORT-9992-GATES: Every readiness score depends solely on executed V842
  owned checks and all existing AST-discovered importing tests under
  gate_policy=current_milestone_only_v1. Require 100.0% owned statement coverage
  without exclusions, pytest, ruff, format, strict mypy with helpers imported
  from defining modules, spec coverage, cold replay, adversarial verification
  and strict row lint. Absent checks fail. Run repository health only after
  gating checks, within a total process budget <=600 seconds. Record commands,
  every failure and timeout in health_run; health never changes scores or verdicts.
- REQ-REPORT-9992-PROFILE: Initialize monotonic clocks at runner entry. Append
  adjacent disjoint spans for launch, input_load, compute, owned_gates,
  cold_replay, artifact_gates, health_run and publication. Emit phase_timings_s,
  task_timestamps (started_at_utc, ended_at_utc, wall_time_s), task_clock_reference,
  runner_identity and phase_timing_basis. Flush boundaries and child heartbeats
  at least every 60 seconds. Timings are descriptive except process safety
  deadlines and the external Victris 1000 ms budget. No model loads occur.
  Every artifact declares target_model; primary JSON remains below 10 MB.

## Scenarios

- SCENARIO-REPORT-9992-VERIFIER: Accept clean -1 and info-only 0 iff loaded,
  not timed out, exit code 0 or 1, max_severity <=0, warning_count=critical_count=0
  and all flags info. Reject severity 1/2, inconsistent counts and malformed reports.
- SCENARIO-REPORT-9992-REPLAY: Rebuild claims from sealed sources in a cold
  process outside the checkout. Reject rehashed invented outcomes, changed
  receipts, coverage or clock drift. Accept byte-identical retained relocations.

## Verification

Owned tests: tests/python/test_v842_capstone_9992.py. Runner:
`JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9992_v842_capstone.py --date 20261208`.
The conductor owns ops/status/changelog/traceability reconciliation afterward.
