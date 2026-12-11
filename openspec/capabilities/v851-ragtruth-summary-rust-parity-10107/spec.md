# V851 RAGTruth Summary Rust parity

## Requirements

### REQ-V851-RUST-1
Authenticate Exp10097 and Exp10098 public evidence. Keep TEST labels and evaluator files closed.
Use all 510 items, 28 item heads, and four token heads. Preserve sealed role order.

### REQ-V851-RUST-2
Use independent Rust float64 math. Forbid unsafe code, unchecked indexing, and panic operations.
Return errors for invalid inputs. Report Kani discipline without claiming a formal proof.

### REQ-V851-RUST-3
Compare every numerical lane with Python and sealed evidence. Require differences at most 1e-12.
Require exact discrete decisions. Include SCoRE, SCOPE, Severity-CTRC, CFC-PAC, CAELUM, and SCRC-I.
Include BB-CRC, BCEA, e-CRC, SLICE, Pure-CAL150 FST-CP, and three Span-FDR branches.

### REQ-V851-RUST-4
Gate only owned code and tests that import changed modules. Require full owned statement coverage.
Require strict types, lint, spec checks, native tests, build, format, and warning-free owned clippy checks.
Use one verifier predicate for clean, info, warning, and critical reports.
Run older suites after gates. Bound health work to 300 seconds. Health results have no gate vote.
Reuse a retained health receipt after local fixes. Keep its source hash and avoid repeated repository suites.

### REQ-V851-RUST-5
Publish exact task identity, integer seed, checksums, rows, per-unit rows, and gate receipts.
Nest component differences under parity_summary. Emit one top-level maximum difference scalar.
Keep primary JSON below 10 MB. Hash large sidecars. Reject altered evidence during cold replay.
Accept synthetic equal-ULP component differences with zero adversarial verifier flags.

### REQ-V851-RUST-6
Start structured clocks at runner entry. Flush timestamped phase lines and child call boundaries.
Keep long calls visible each minute. Stop measurement before 3300 seconds.
Report timing without timing assertions. Load no model. Generate no tokens. Claim no TEST efficacy.

## Scenarios

### SCENARIO-V851-RUST-1
Valid sealed evidence loads. Changed hashes, roles, private paths, and head counts fail.

### SCENARIO-V851-RUST-2
Malformed native inputs return errors. Safety scans reject unsafe blocks and panic operations.

### SCENARIO-V851-RUST-3
Both languages match sealed scores and decisions. Changed scores, policies, and token decisions fail.

### SCENARIO-V851-RUST-4
Missing gates or coverage disqualify readiness. Historical failures cannot change readiness.
Verifier severity -1 and 0 pass. Severity 1 and 2 fail.

### SCENARIO-V851-RUST-5
The standalone CLI cold-replays valid evidence outside the checkout. Rehashed numerical changes fail.
Equal-ULP synthetic payloads pass adversarial_verify.py --json with flag_count zero.
A zero token error and positive item error pass strict row lint.

### SCENARIO-V851-RUST-6
The runner publishes complete measured receipts. Tests exercise entry, child calls, and bounded health failures.
