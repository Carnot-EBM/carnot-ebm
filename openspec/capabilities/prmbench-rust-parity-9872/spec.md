# PRMBench Rust parity (Exp9872, V833)

## REQ-REPORT-9872-PARITY

Implement a standalone pure Rust float64 scorer with `forbid(unsafe_code)`.
Replay all 13 frozen PRMBench_Preview arms in Lane A and Pure-CAL100 Lane B
on TRAIN300, CAL100 and TEST200. Authenticate Exp9867 and Exp9868 feature,
head and prediction evidence by SHA-256. Never open any label file.
Linear, length-only, cubic KAN-TSL and whitened sparse-GP formulas must match
the sealed Python producer. Preserve the KAN-TSL/KAEM anchors 2503.01195 and
2506.14167 without claiming a new theorem or fitting a new head.

### SCENARIO-REPORT-9872-PARITY

For all 600 unique ordered identities, require absolute probability differences
at most 1e-12 and exact primary and selective decisions at every alpha.
Lane A replays SAFER, SCoRE and SCRC. Lane B replays TRAIN-only OOF-quantile
FST-CP, its family correction and sealed 2610.35821 e-Closure thresholds.
Keep TEST200 labels sealed, and record zero label reads and unsafe blocks.
Reject malformed shapes, nonfinite values, invalid certificates and drift.

## REQ-REPORT-9872-SCHEMA

Emit one top-level `max_abs_prob_diff_all_heads` float. Nest arm, split and
rule comparisons in `parity_breakdown` and authenticated `per_unit_rows`.
Report batch scoring milliseconds descriptively, excluding JSON IO and
startup. No wall-clock speedup or duration is a scientific pass/fail gate.

### SCENARIO-REPORT-9872-SCHEMA

The primary artifact names Exp9872 and milestone 2026.12.833, declares no
model load, includes all required provenance, timings and receipts, and has
a canonical reproducibility checksum. Cold replay from outside the checkout
recomputes both languages and rejects even rehashed scientific tampering.

## REQ-REPORT-9872-GATES

Readiness requires actual owned pytest, 100.0 percent statement coverage with
zero exclusions, AST consumer discovery, ruff, formatting, strict mypy,
spec coverage, Rust formatting/build/tests/clippy, zero unsafe code, cold
replay, adversarial verifier severity zero and strict verdict-row lint.
Include existing tests that import any changed module. Record legacy library
diagnostics separately if the exact cargo invocation reports only old code.
Every artifact reporting readiness uses `current_milestone_only_v1`.

### SCENARIO-REPORT-9872-GATES

Missing, failed or unrun current checks fail readiness. Run one bounded
repository pytest health pass after owned checks and record commands,
passes, failures, timeouts and wall time with `affects_gate=false`.
Health outcomes and descriptive timings never change scientific readiness.
Preserve historical modules, binaries, manifests and research conductor bytes.

## Verification

Owned tests: `tests/python/test_prmbench_rust_parity_9872.py` and native unit
tests in `contrastive_energy_9872.rs`. The 600-item CLI comparison and cold
replay cover applicable E2E-004 cross-language serialization behavior.
Ops and traceability reconciliation belongs to the conductor after exit.
