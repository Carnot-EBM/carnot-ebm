# V855 MuSR Rust parity

## Requirements

- REQ-V855-MUSR-RUST-1: Authenticate Exp10157 and Exp10146 evidence before numerical work.
  Keep all 300 items and 31 heads. Keep TEST90 labels closed.
  Recover CAL operands from public paired factors. Do not fit heads.
- REQ-V855-MUSR-RUST-2: Use pure Rust with checked bounds and finite float64 operands.
  Forbid unsafe code and panic operations. Report Kani discipline without claiming formal proof.
  Recompute CIC, SHIFT-JEV, GeoCA, TECP, CPR, CompCRC, FST-CP, e-CRC, and SLICE.
  Include every other sealed item policy and BCEA action.
- REQ-V855-MUSR-RUST-3: Compare every item and head with Exp10157 within 1e-12.
  Require exact decisions. Keep equal ULP values stable.
  Forbid score, rate, mean, and delta substrings in row parity keys.
- REQ-V855-MUSR-RUST-4: Gate only owned files and AST importers.
  Require complete tests, strict types, lint, spec checks, and 100.0 percent owned Python statements.
  Reject missing duration. Accept clean and info-only verifier reports through one predicate.
  Reject warning and critical reports. Require strict row lint on the final schema.
- REQ-V855-MUSR-RUST-5: Bind identity, seed, code, binary, sources, and payload with SHA256.
  Emit all required artifact fields. Keep primary JSON below ten million bytes.
  Hash sidecars. Cold replay must recompute science and reject rehashed changes.
  Older failures cannot change readiness. Record a bounded health run after gates.
- REQ-V855-MUSR-RUST-6: Start clocks at runner entry. Report positive finite duration and structured phase spans.
  Flush timestamped progress at phase and subprocess boundaries. Keep heartbeat gaps below 60 seconds.
  Stop measurement before 3300 seconds. Keep the health run within 120 seconds.

## Scenarios

- SCENARIO-V855-MUSR-RUST-1: Changed source hashes, item rosters, or head sets fail closed.
- SCENARIO-V855-MUSR-RUST-2: Missing operands, nonfinite values, and bad indices return errors.
- SCENARIO-V855-MUSR-RUST-3: Equal ULP and mixed 1e-14/0.0 rows pass both artifact checkers.
- SCENARIO-V855-MUSR-RUST-4: All four verifier severity branches use one acceptance predicate.
- SCENARIO-V855-MUSR-RUST-5: Real native replay passes. Rehashed numerical and sidecar changes fail.
- SCENARIO-V855-MUSR-RUST-6: The CLI publishes measured gates, phase spans, and separate historical health receipts.

## Scope

Parity establishes numerical agreement only. It gives no efficacy or speed claim.
The operator delegates ops and traceability reconciliation to the conductor.
