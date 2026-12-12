# V852 RAGTruth QA Rust parity

This capability implements FR-05, FR-08, NFR-01, and NFR-02.

## REQ-V852-QA-RUST-1
Authenticate Exp10111, Exp10112, fitted heads, and the prediction seal.
Use all 600 ordered items. Keep TEST annotations closed.

## REQ-V852-QA-RUST-2
Use independent Rust float64 arithmetic. Reject invalid bounds, shapes, and nonfinite values.
Forbid unsafe blocks and panic operations. Pass format, build, tests, and strict clippy checks.
Kani discipline does not claim a formal Kani proof.

## REQ-V852-QA-RUST-3
Compare 29 item heads and five token heads against Python and the seal.
Include rank gap attribution 2612.12950 and critical attribution 2612.12952.
Include CompCRC 2611.11114, SCoRE, SCOPE, Severity-CTRC, CFC-PAC, CAELUM, and SCRC-I.
Include BB-CRC, BCEA, Betting e-CRC, SLICE, Pure-CAL180 FST-CP, and three Span-FDR methods.
Require finite differences at most 1e-12. Require exact discrete decisions.

## REQ-V852-QA-RUST-4
Gate only owned code and direct importers found through AST inspection.
Require complete gate receipts and 100.0 percent owned statement coverage without exclusions.
Use one verifier predicate for clean, info, warning, and critical reports.
Run older tests after gates. Bound health checks to 300 seconds. Give health no gate vote.

## REQ-V852-QA-RUST-5
Publish exact task identity, seed 10121, SHA256 checksum, clocks, and runner identity.
Use gate_policy current_milestone_only_v1. Declare no model load and no oracle verifier.
Publish item rows, head rows, sidecar hashes, and one top-level parity scalar.
Keep parity_summary keys free of score, rate, mean, and delta substrings.
Keep the primary JSON below 10 MB. Do not gate measured wall time.

## REQ-V852-QA-RUST-6
Flush timestamped phase messages. Emit heartbeats during long native calls.
Start phase clocks at runner entry. Support cold replay outside the checkout.
Reject changed code, source evidence, retained outputs, and rehashed summary changes.

## SCENARIO-V852-QA-RUST-1
Changed source hashes, seal links, or row order must fail authentication.

## SCENARIO-V852-QA-RUST-2
Malformed native operands must return errors without unsafe blocks or unchecked indexing.

## SCENARIO-V852-QA-RUST-3
All numerical lanes match the seal and Python within 1e-12. All discrete values match exactly.

## SCENARIO-V852-QA-RUST-4
Missing gates or incomplete coverage must fail readiness. Old health failures must not change readiness.

## SCENARIO-V852-QA-RUST-5
Equal ULP summaries pass adversarial_verify.py --json.
Mixed 1e-14 and zero summary rows pass verdict_row_consistency_lint.py --strict with exit zero.

## SCENARIO-V852-QA-RUST-6
Cold replay recomputes both implementations. Rehashed output changes fail replay.
