# V837 tool-output pure Rust parity (Exp9924)

Status: implemented; gates are recorded by Exp9924. FR-05, FR-08, NFR-01, NFR-02.

## REQ-REPORT-9924-CUSTODY
Authenticate Exp9919 admission and Exp9920 frozen heads and prediction seals.
Use only public features, numerical calibration operands and frozen parameters.
Open no evaluator annotation or span vault. Do not invoke or load a generator.
Keep all existing sources and scripts/research_conductor.py unchanged.
Check 900 unique tool-output contexts in TRAIN360, CAL240, TEST300 order.

## REQ-REPORT-9924-PARITY
Implement an independent float64 Rust scorer with forbidden unsafe code.
Match all 17 item heads and four temporal token heads within 1e-12.
Match item cuts, FST-CP, DS-CP sets, CFC-PAC, e-Closure, item BH/BY,
pooled and per-document window BH/e-BH, and token/window BH/BY exactly.
Preserve byte offsets and all 900 contexts. Compare both fresh scorers to
Exp9920 seals. Numerical rank ties use the 1e-12 score envelope.
Recover omitted null multisets from sealed CAL survival tables.
Recover omitted DS-CP numerical residual operands from TRAIN/CAL rank
constraints only. Never send TEST predictions or decisions as Rust operands.
Do not claim held-out efficacy, exchangeability, or a new certificate theorem.

## SCENARIO-REPORT-9924-BOUNDARIES
Reject missing/nonfinite features, malformed certificates, wrong populations,
invalid token alignment, altered offsets, changed scores and changed decisions.
Use inclusive score cuts and conservative upper-tail ranks at ties.

## REQ-REPORT-9924-GATES
Run tests before implementation and retain real command receipts.
Require 100 percent owned Python statements without exclusions, lint, format,
strict typing, spec references, AST importer discovery and native validation.
Run cargo fmt --check, clippy, test and release build. Separate pre-existing
workspace diagnostics from owned-binary checks under current_milestone_only_v1.
Measure native coverage without rebuilding reference sources.
Require outside-checkout cold replay, zero adversarial severity and strict row lint.
Missing checks fail. Historical health runs occur once after gates with a cap;
record failures and timeouts with affects_gate=false. Timing never gates.

## REQ-REPORT-9924-ARTIFACT
Publish experiment_id integer 9924, task_id exp9924-tool-rust-parity,
and milestone 2026.12.837. Tests assert these before canonical publication.
Emit only max_abs_prob_diff_all_heads and max_abs_token_score_diff as top-level
maxima. Keep subset measurements within parity_breakdown.
Retain disjoint monotonic phase spans, task timestamps, provenance, checksums,
readiness, per-unit records and descriptive Rust/Python batch timings.
Stop measurement by 3300 seconds and publication by 4800 seconds.
