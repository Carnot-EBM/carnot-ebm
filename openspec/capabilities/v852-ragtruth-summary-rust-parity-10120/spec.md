# V852 RAGTruth Summary Rust parity

This capability implements FR-05, FR-08, NFR-01, and NFR-02.
It closes the Exp10107 report schema failure. It preserves the frozen numerical work.

## Requirements

### REQ-V852-SUMM-RUST-1
Authenticate Exp10097 admission and Exp10098 fitted heads. Keep TEST labels closed.
Use all 510 Summary items, 28 item heads, and four token heads.
Include token_critical_attribution from arXiv:2612.12952.

### REQ-V852-SUMM-RUST-2
Use safe Rust float64 operations. Reject invalid shapes, bounds, and nonfinite values.
Forbid unsafe blocks, unchecked indexing, and panic operations. Pass build, tests, format, and strict owned clippy.
Report Kani discipline without claiming a formal Kani proof.

### REQ-V852-SUMM-RUST-3
Compare independent Python and Rust outputs against sealed public evidence.
Require absolute differences at most 1e-12 and exact agreement for every decision.
Cover SCoRE, SCOPE, Severity-CTRC, CFC-PAC, CAELUM, SCRC-I, BB-CRC, and BCEA.
Cover Betting e-CRC, SLICE, Pure-CAL150 FST-CP, and all three Span-FDR methods.
Use these component names: prob_all_heads_diff, tok_head_diff, sc_conformal_diff, scope_diff, sev_ctrc_diff,
cfc_pac_diff, caelum_diff, bbcrc_bcea_diff, ecrc_slice_diff, fst_cp_diff, and span_fdr_diff.
Forbid score, rate, mean, and delta substrings in component names.
Emit only max_abs_parity_diff_overall as the top-level parity scalar.

### REQ-V852-SUMM-RUST-4
Gate only owned code and tests that import changed modules through AST imports.
Require passing tests, strict types, lint, spec checks, and 100.0% owned statement coverage.
Use verifier_check for clean, info, warning, and critical branches.
Run historical checks after gates. Bound health checks to 300 seconds and retain all failures and timeouts.
Health results and measured timing must never change readiness.

### REQ-V852-SUMM-RUST-5
Publish experiment 10120, task exp10120-ragtruth-summary-rust-parity, milestone 2026.12.852, and integer seed 10120.
Emit gate_policy current_milestone_only_v1 and all required custody, timing, runner, and verification fields.
Emit rows and per_unit_rows. Hash large sidecars and the primary payload.
Keep primary JSON below 10 MB. Reject changed evidence during cold replay.
Require zero adversarial flags for equal-ULP component differences of 1.3322676295501878e-15.
Require strict row lint exit zero when sc_conformal_diff is 1.42e-14 and tok_head_diff is zero.

### REQ-V852-SUMM-RUST-6
Start structured clocks at runner entry. Flush timestamps at phase and child boundaries.
Emit heartbeats within 60 seconds during long calls. Write files in chunks of at most 200 lines.
Stop measurement before 3300 seconds. Load no model and generate no tokens.

## Scenarios

### SCENARIO-V852-SUMM-RUST-1
Valid sealed inputs load. Changed hashes, roles, private paths, or head counts fail.

### SCENARIO-V852-SUMM-RUST-2
Malformed native inputs return errors. Scans reject unsafe blocks, panic operations, and unchecked indexing.

### SCENARIO-V852-SUMM-RUST-3
All policy and token outputs match. Changed numbers, discrete decisions, and token decisions fail.

### SCENARIO-V852-SUMM-RUST-4
Missing gates or coverage fail readiness. Historical failures do not change readiness.
Verifier severities -1 and 0 pass. Severities 1 and 2 fail.

### SCENARIO-V852-SUMM-RUST-5
Cold replay works outside the checkout. Rehashed changes fail.
Equal-ULP synthetic payloads pass adversarial verification with zero flags.
Mixed positive conformal differences and zero token differences pass strict row lint.

### SCENARIO-V852-SUMM-RUST-6
The CLI retains measured receipts, entry clocks, child boundaries, and bounded health failures.
