# V838 NLI FEVER Rust parity (Exp9937)

## Requirements

- REQ-NLIRUST-9937: Score all 900 admitted items and exactly 19 frozen heads in safe float64 Rust. Include linear, length, cubic KAN, RBF SVGP, temporal, and ten transfer heads. Match independent Exp9933 probabilities within 1e-12.
- REQ-NLIRUST-9937-1: Apply frozen Pure-CAL240 FST-CP, HG-CRC evidence-length groups, DS-CP, CSA, e-Closure, SAFER, SCoRE, and SCRC. Require exact decision agreement. Never open evaluator annotations. Reconstruct omitted numeric DS calibration residuals from sealed TRAIN/CAL rank equations; never use TEST decisions as scoring operands.
- REQ-NLIRUST-9937-2: Emit one top-level probability difference. Nest all head and split differences in parity_breakdown. Publish exact integer experiment_id 9937, task_id exp9937-nlifever-rust-parity, and milestone 2026.12.838.
- REQ-NLIRUST-9937-3: Start the monotonic clock inside main at runner entry. Append six disjoint closed phase spans to an event log. Never read a preparation clock or file modification time.
- REQ-NLIRUST-9937-4: Qualify only owned code and its AST-discovered test consumers. Require complete Python statement coverage with no exclusions, native line and function coverage, owned build/test/clippy, lint, strict typing, spec linkage, outside-checkout replay, adversarial verification, and strict verdict-row lint. Missing checks fail. Use current_milestone_only_v1.
- REQ-NLIRUST-9937-5: Run bounded repository pytest and workspace Rust health after gates. Record failures, timeouts, and elapsed time with affects_gate=false. Scoring times are descriptive only. Stop measurement by 3300s and publication by 4800s.

## Scenarios

- SCENARIO-NLIRUST-9937-1: Full frozen population reproduces all head scores and certification decisions with zero annotation reads and zero unsafe Rust tokens.
- SCENARIO-NLIRUST-9937-2: Reordered IDs, changed probabilities, changed decisions, malformed operands, changed seals, or rehashed artifact drift fail closed.
- SCENARIO-NLIRUST-9937-3: A stale preparation clock cannot change runner start. Event spans remain ordered and disjoint. Health failures and slower scoring do not change readiness.

## Verification

Run the owned pytest coverage, Rust unit tests and release binary, rustfmt, clippy-driver, ruff, strict mypy, spec coverage, cold replay, adversarial verifier, and strict row lint. The full Python suite and workspace Rust checks form a bounded health run. Cross-language serialization and full-population native inference exercise E2E-004. No GPU model is loaded.
