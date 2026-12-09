# V845 TruthfulQA zero-unsafe Rust parity (Exp10030)

## Requirements

- REQ-RUST-10030-CUSTODY: Authenticate Exp10025, Exp10026 and their retained public
  feature, fitted-head, prediction and seal bytes. Read no evaluator annotation
  files. Reconstruct omitted CAL numerical loss operands from authenticated
  TRAIN/CAL rank diagnostics only; retain their provenance. label_access_count=0.
- REQ-RUST-10030-PARITY: Independently evaluate all 24 frozen item heads across
  TRAIN300/CAL216/TEST300 (816 unique ordered items) in Python and pure Rust.
  Probability, Betting e-CRC logwealth/bounds and SLICE e-values differ by at most
  1e-12. Every decision agrees, including Pure-CAL216 FST-CP, e-CRC, Hoeffding,
  Empirical Bernstein, HG-CRC group banks, DS-CP, CSA, CLIFT and e-Closure.
  Replaying frozen certificates does not establish target-domain efficacy.
- REQ-RUST-10030-SAFETY: Forbid Rust unsafe code; token-aware regex scan records
  zero unsafe blocks. Rust formatting, clippy, unit tests and release build pass.
- REQ-RUST-10030-GATES: Readiness uses only complete executed owned checks and
  discovered importing tests. Require 100 percent new Python statements with no
  exclusions; native line/function counters cover new Rust. Require AST importer
  inventory, ruff lint/format, strict mypy, spec coverage, outside-checkout cold
  numerical replay, unified adversarial predicate and strict verdict row lint.
  Historical full Python tests run once after gates with a safety timeout and
  retained failures/timeouts; health_run.affects_gate=false.
- REQ-RUST-10030-PROVENANCE: Exact typed identity experiment_id=10030,
  task_id=exp10030-truthfulqa-rust-parity, milestone=2026.12.845, random_seed=10030,
  gate_policy=current_milestone_only_v1 and SHA256 reproducibility checksum.
  Runner-entry clock closes append-only adjacent monotonic phase spans across
  launch, input_load, compute, owned_gates, cold_replay, artifact_gates,
  health_run, publication. Speedup and durations are descriptive measurements.
  Keep subset numerical maxima inside parity_breakdown to avoid duplicate
  top-level floating-point aliases. Preserve all pre-existing source files.

## Scenarios

- SCENARIO-RUST-10030-REPLAY: Real release binary and independent Python batch
  reproduce sealed probabilities and decisions, then a fresh process outside
  the checkout authenticates retained bytes and recomputes every numerical lane.
  Changed identities, numbers, decisions, hashes and missing checks fail closed.
- SCENARIO-RUST-10030-SEVERITY: Clean max_severity=-1/exit0/empty flags passes;
  info-only max_severity=0/exit1 passes; warning=1 and critical=2 fail closed.
- SCENARIO-RUST-10030-BOUNDARY: Test empty/invalid shapes, malformed input,
  invalid calibration, repeated IDs, nonfinite operands, and numerical ties.
- SCENARIO-RUST-10030-HEALTH: A failed or timed-out historical suite remains
  visible without changing the owned verdict or readiness score.

## Verification

Applicable E2E: direct public-feature Python/Rust round trip and authenticated
outside-checkout cold replay (ops/e2e-test-plan.md E2E-003/004 principles).
Reconciliation of ops and BMAD files is delegated to the conductor by operator.
