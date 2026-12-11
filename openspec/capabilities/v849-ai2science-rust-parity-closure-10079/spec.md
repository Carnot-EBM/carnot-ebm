# V849 ARC science Rust parity

This task advances FR-05, FR-08, NFR-01, and NFR-02.
Parity does not establish efficacy or hardware speedup.

## REQ-V849-AI2SCIENCE-RUST-1
Authenticate Exp10068 static rows and Exp10069 heads, policies, predictions, and seals.
Use all 900 items and all 26 heads. Keep TEST300 annotations closed.
Recover CAL loss operands only from authenticated public pair diagnostics.

### SCENARIO-V849-AI2SCIENCE-RUST-1
Reject changed hashes, roles, identities, populations, parameters, and ambiguous CAL operands.

## REQ-V849-AI2SCIENCE-RUST-2
Score linear, length, spline, sparse GP, and TOUCKAN heads with independent Rust float64 operations.
Use checked access and finite guards. Forbid unsafe code and panic operations in scoring paths.
This applies Kani-style discipline. It does not claim a Kani proof.

### SCENARIO-V849-AI2SCIENCE-RUST-2
Reject malformed dimensions, bad scales, nonfinite values, invalid orders, and bad CLI inputs without panic.

## REQ-V849-AI2SCIENCE-RUST-3
Recompute SCRC-I, CTRC CVaR, BB-CRC, RBWA-CRC, BCEA, Betting e-CRC, SLICE, and Pure-CAL240 FST-CP.
Compare all numeric outputs with Python and authenticated Exp10069 diagnostics within 1e-12.
Require full decision agreement at all three alpha values.

### SCENARIO-V849-AI2SCIENCE-RUST-3
Check every head, item, grid, wealth order, batch, pair, and role-specific BCEA action.
Reject changed numeric values and discrete decisions.

## REQ-V849-AI2SCIENCE-RUST-4
Gate only owned files and AST-discovered direct importers.
Require build, Rust tests, clippy, format, strict types, spec checks, and complete owned Python statement coverage.
Use one verifier predicate for clean, info, warning, and critical reports.

### SCENARIO-V849-AI2SCIENCE-RUST-4
Fail missing checks and incomplete coverage. Keep historical health results outside every gate.
Reject unsafe blocks and tautological comparisons.

## REQ-V849-AI2SCIENCE-RUST-5
Publish task identity, clocks, hashes, rows, per-item metrics, diagnostics, coverage, and raw check receipts.
Use current_milestone_only_v1. Report timings without timing assertions.
Use seed 10079. Load no model. Set verifier_is_oracle to false.

### SCENARIO-V849-AI2SCIENCE-RUST-5
Assert exact identities and SHA256 checksums. Reject rehashed aggregate or source tampering during native cold replay.
Run cold replay outside the checkout with PYTHONPATH removed.

## REQ-V849-AI2SCIENCE-RUST-6
Flush timestamps at phase boundaries and before and after every child process.
Emit child heartbeats within 60 seconds. Stop measurements before 3300 seconds.
Bound post-gate repository health to 300 seconds. Record every observed failure and timeout.

### SCENARIO-V849-AI2SCIENCE-RUST-6
Run the runner with date 20261211. Retain bounded health logs and final gate evidence.
Leave shared modules, prior references, conductor, and reconciliation files unchanged.

The diagnostic V848 files remain unchanged.
All component float64 differences use parity_summary with keys prob_all_heads,
scrc_ctrc, bbcrc_bcea, ecrc_slice, and fst_cp. Head rows use the same nested map.
Only max_abs_parity_diff_overall is a top-level parity scalar.
SCENARIO-V849-AI2SCIENCE-RUST-5 also requires a full-schema synthetic payload
whose five differences tie at 1.3322676295501878e-15. The unmodified adversarial
verifier must report flag_count equal to zero. No top-level metric aliases are allowed.
The owned clippy-driver gate checks the new binary with warnings denied.
The package clippy command runs in bounded health because its library is unchanged.
Coverage counts every owned Python statement, including the runner, with no exclusions.
The scoring discipline follows https://arxiv.org/abs/2607.01504.
