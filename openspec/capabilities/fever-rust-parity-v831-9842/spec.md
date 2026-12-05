# V831 FEVER Rust parity (Exp9842)

- **REQ-REPORT-9842-PARITY:** Score the authenticated 900 FEVER Gold Evidence
  items in TRAIN450/CAL150/TEST300 order, without label reads, fitting or model
  loading. Independently replay float64 linear localized, probability/length,
  combined (duplicate length removed), KAN-TSL cubic spline and frozen QA
  localized/combined, dialogue and general transfer heads in pure safe Rust.
  Replay Lane A SCRC/SAFER/SCoRE/FST-CP and retained PAC betting decisions,
  and all four Lane B TRAIN-only Pure-CAL150 heads with their frozen policies.
  All probabilities must match Python and both Exp9838 seals within 1e-12;
  every decision at every alpha must agree exactly. FR-05/FR-08/NFR-01/NFR-02.
- **SCENARIO-REPORT-9842-PARITY:** Real 900-item binary replay, spline clipping,
  duplicate-length projection, inclusive cuts, null certificates, SCoRE ceil
  bins, malformed parameters/policies, missing/duplicate/reordered identities,
  nonfinite predictions, altered seals and forbidden evaluator aliases.
- **REQ-REPORT-9842-SCHEMA:** Emit exactly one top-level probability difference,
  max_abs_prob_diff_all_heads, and one agreement rate. Per-head, split, rule
  and sealed subset differences belong in parity_breakdown and hashed
  per_unit_rows. Summary rows contain counts and head names only. Report
  scoring batch timing descriptively, never as a qualification threshold.
- **SCENARIO-REPORT-9842-SCHEMA:** The unchanged adversarial verifier reports
  max_severity zero and zero TAUTOLOGY flags; rehashed semantic drift fails.
- **REQ-REPORT-9842-GATES:** current_milestone_only_v1 qualifies executed owned
  tests and AST-discovered importer tests, 100% Python statements with zero
  exclusions, 100% owned Rust lines/functions, zero unsafe keyword tokens,
  release build, cargo test, owned clippy, rustfmt, ruff/format, strict mypy,
  spec coverage, outside-checkout cold replay, verifier and strict row lint.
  Preserve historical files and conductor bytes. Gate readiness fails closed
  for absent checks. Publish receipts, phase timing, checksum and provenance.
  Run the full Python suite once afterward in a bounded health_run recording
  failures and timeouts with affects_gate=false. Stop measurements by 3300s,
  reserve 1200s verification and 300s publication within a 4800s process cap.
- **SCENARIO-REPORT-9842-GATES:** Missing/failed gates or incomplete coverage
  disqualify; historical failures/timeouts and timing never alter readiness.
  Exercise CLI publication/replay, coverage accounting and native counters.
