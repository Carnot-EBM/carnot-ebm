# V835 summarization shifted continuous self-learning (Exp9895)

## Requirements

- REQ-REPORT-9895-AUTH: Authenticate Exp9893 public STREAM450 and static views,
  Exp9888 cohort and label authority, and Exp9825 frozen HaluEval/qa heads using
  local fixed SHA256 pins. Own all pin, label, decision and checkpoint helpers;
  never import Exp9894. Decode only TRAIN450 and CAL150 label scalars; zero
  TEST300 label access, including during replay and diagnostics.
- REQ-REPORT-9895-LEARN: Run 15 length-ordered blocks of 30 across exactly six
  arms: adaptive_localized_energy, adaptive_kan_tsl_refit,
  adaptive_probability_length_rich, adaptive_scale_bias,
  legacy_1d_adaptive_kan_tsl, frozen_qa_prior. Seal every block before release;
  fit cumulative released labels only. CAL150 selects rollback and never enters
  candidate fitting. Full-vector cubic spline refit must reach all 16 features.
- REQ-REPORT-9895-RECOVERY: Fresh processes must execute uninterrupted exit0,
  genuine exit73 after seven completed blocks with block7 predictions durable,
  and resumed exit0. Entire final states and sealed TEST300 predictions must
  match bit-exactly, with max absolute difference 0.0 (E2E-020).
- REQ-REPORT-9895-SHADOWS: Run five V835 descriptive diagnostic proxies:
  CFC-PAC 2603.27403, CiteGuard BH-FDR 2609.15830, Paraphrase-Aware UQ
  2610.04239, DUET dual projection 2611.29269, Screened HardNet++ 2611.41793.
  Retain V834 through V825 diagnostics. Declare missing measurements honestly;
  use prior releases only for calibration and current labels only for post-release
  diagnostics. Assert whole learner hashes before/after match and set
  affects_predictions=false and affects_updates=false. Claim no paper reproduction.
- REQ-REPORT-9895-SEAL: Seal six-arm predictions on all 300 TEST300 items
  before any audit. Report null, never efficacy, when owned checks pass;
  disqualify incomplete gates. Exact integer experiment_id=9895,
  task_id=exp9895-summ-shifted-self-learning, milestone=2026.12.835.
- REQ-REPORT-9895-GATES: Gate only current owned code and importing tests;
  run owned pytest with 100.0 percent statements and zero exclusions, AST
  isolation/importer checks, ruff check/format, strict mypy, spec coverage,
  outside-checkout cold replay, adversarial verifier severity0 and strict row lint.
  Missing/unrun checks fail closed. Run bounded repository health once afterward,
  record every failure/timeout with affects_gate=false. No timing-based gates.
  Every scored artifact uses gate_policy=current_milestone_only_v1.
- REQ-REPORT-9895-TIMING: Persist task-local UTC start/end and disjoint monotonic
  phase spans, report no-model-load substrate and zero generated tokens, and
  flush phase, subprocess and per-block progress. Measurement ends by3300s;
  verification and publication fit within the4800s safety budget.

## Scenarios

- SCENARIO-REPORT-9895-AUTH: Reject drift, duplicate identities and forbidden roles.
- SCENARIO-REPORT-9895-LEARN: Check prior identity, analytic gradients, full-vector
  reach, rollback and released-only optimizer inputs.
- SCENARIO-REPORT-9895-RECOVERY: Execute real0/73/0 workers and compare seals.
- SCENARIO-REPORT-9895-SHADOWS: Mutate future outcomes; earlier traces stay fixed.
- SCENARIO-REPORT-9895-SEAL: Replay exported block heads and reject tampered seals.
- SCENARIO-REPORT-9895-GATES: Check identity before canonical publication, gate
  fail-closed behavior and health isolation; exercise CLI and process safety caps.

## Verification status

Owned checks passed: 27 tests, 100.0 percent statements with zero exclusions,
ruff check/format, strict mypy, spec coverage, local AST isolation, outside-checkout
cold replay, adversarial severity0 and strict row consistency. Real E2E-020 workers
returned0/73/0; final states and 1800 sealed TEST300 predictions matched exactly.
All 15 blocks completed, with zero TEST300 label access. The bounded repository
health receipt is non-gating and travels with the final artifact. Ops and traceability
reconciliation is delegated to the conductor by the operator's final task instruction.
