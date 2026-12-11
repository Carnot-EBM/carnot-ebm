# V850 Data2txt Rust parity

## Requirements

- REQ-V850-RUST-PARITY-1: Authenticate Exp10083 and Exp10084 public evidence. Score all 600 items without evaluator access.
- REQ-V850-RUST-PARITY-2: Use checked Rust bounds and finite guards. Forbid unsafe code and panic operations.
- REQ-V850-RUST-PARITY-3: Recompute 27 item heads, three token heads, every conformal lane, and three Span-FDR procedures.
- REQ-V850-RUST-PARITY-4: Gate only owned code and AST importers. Require full owned statement coverage and strict checks.
- REQ-V850-RUST-PARITY-5: Require float64 differences below 1e-12 and exact decisions. Nest component differences in parity_summary.
- REQ-V850-RUST-PARITY-6: Publish signed evidence below 10 MB. Retain clocks, seeds, sidecars, health receipts, and cold replay.

## Scenarios

- SCENARIO-V850-RUST-PARITY-1: Public CAL pair factors recover binary losses. Public tail diagnostics supply equivalent severity operands.
- SCENARIO-V850-RUST-PARITY-2: Invalid shapes, bounds, scales, and numbers return errors. Valid inputs complete without panics.
- SCENARIO-V850-RUST-PARITY-3: Compare Python, Rust, and sealed predictions. Recompute all policy grids and Span-FDR decisions.
- SCENARIO-V850-RUST-PARITY-4: Missing gates disqualify. Historical failures have no gate vote. Test all four verifier severity branches.
- SCENARIO-V850-RUST-PARITY-5: Equal component ULP differences produce no adversarial flags. Emit one top-level parity scalar.
- SCENARIO-V850-RUST-PARITY-6: Outside-checkout replay passes. Rehashed prediction or summary drift fails. Keep V849 files unchanged.

## Scope

Apply FR-05, FR-08, NFR-01, and NFR-02 to frozen CPU replay.
Use Kani discipline from https://arxiv.org/abs/2607.01504.
Do not claim a formal Kani proof or new statistical efficacy.
Keep upstream adaptation limits for CFC-PAC, CAELUM, Smoothed-CT, and CiteGuard.
Timing is descriptive. Keep health runs below 300 seconds.
The conductor updates ops and traceability files after this task.
