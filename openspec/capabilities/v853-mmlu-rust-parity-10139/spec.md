# V853 MMLU Rust parity

Status: implemented. The runner records validation receipts.
This task checks frozen numerical behavior. It makes no model efficacy claim.

## REQ-V853-MMLU-RUST-1

Authenticate the public Exp10135 inputs, heads, choices, policies, and prediction seal.
Use all 900 cais/mmlu items and all 30 frozen heads.
Include hallufield_thermo_energy. Never open annotation files or the evaluator vault.
Preserve the passed Exp10120 and Exp10121 files and receipts.

## SCENARIO-V853-MMLU-RUST-1

Reject changed hashes, missing heads, changed roles, or changed item order.
Recover CAL operands from public pair factors. Record zero label file access.

## REQ-V853-MMLU-RUST-2

Compute each head and policy in pure Rust float64.
Forbid unsafe blocks, unchecked indexing, unwrap, expect, and panic operations.
Use checked bounds, finite guards, bounded input sizes, and bounded recursion.
Describe Kani discipline without claiming a formal Kani proof.

## SCENARIO-V853-MMLU-RUST-2

Malformed operands return errors. Rust unit tests cover numerical boundaries and invalid shapes.
Build, test, rustfmt, and owned clippy checks must pass.

## REQ-V853-MMLU-RUST-3

Compare independent Python and Rust outputs with sealed public numerical evidence.
Require absolute numerical differences at most 1e-12.
Check GeoCA, TECP, CPR, CompCRC, SCoRE, SCOPE, CFC-PAC, CAELUM, SCRC-I, BB-CRC, BCEA, e-CRC, SLICE, and FST-CP.
Keep float ties safe at decision boundaries. Retain each decision comparison and any tie evidence.

## SCENARIO-V853-MMLU-RUST-3

Test equal ULP rows and mixed 1e-14 and zero differences.
Use diff keys without score, rate, mean, or delta substrings.
Both artifact checkers must accept synthetic rows and the final schema.

## REQ-V853-MMLU-RUST-4

Gate only owned files and tests that import changed modules, found through AST inspection.
Require strict types, direct defining-module imports, lint, spec coverage, and 100 percent owned statement coverage.
Use one verifier predicate for clean, info, warning, and critical reports.
Info reports with flags and exit code one must pass.

## SCENARIO-V853-MMLU-RUST-4

Missing checks fail readiness. Warning and critical reports fail verification.
Clean and info reports pass. Historical failures never change readiness.

## REQ-V853-MMLU-RUST-5

Publish the complete required identity, custody, timing, gate, health, and numerical schema.
Use seed 10139 and a SHA256 reproducibility checksum.
Keep the primary JSON below 10 MB. Hash large numerical sidecars.
Cold replay must recompute both languages and reject changed evidence or summaries.

## SCENARIO-V853-MMLU-RUST-5

Publish a private candidate and replay it outside the checkout.
Reject changed checksums, code, sources, sidecars, and numerical summaries.

## REQ-V853-MMLU-RUST-6

Start clocks at runner entry. Flush timestamped progress at phase and subprocess boundaries.
Emit heartbeats at intervals no greater than 60 seconds during long calls.
Stop measurement within 3300 seconds. Bound post-gate health work to 300 seconds.
Report timing without using it as a scientific gate.
Leave ops and traceability reconciliation to the conductor.

## SCENARIO-V853-MMLU-RUST-6

Run the dated CLI, owned checks, cold replay, and bounded historical health checks.
Record each health failure and timeout. Do not push changes.
