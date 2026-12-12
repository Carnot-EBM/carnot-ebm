# V853 unconditional capstone reconciliation

## REQ-V853-CAP-1: Authenticate outcomes

Retain all eleven upstream tasks and the capstone receipt.
Require exact experiment and task identities, milestone `2026.12.853`, integer seeds, and SHA256 receipts.
Bind claims to pinned source bytes. Missing receipts supply no measurements.

### SCENARIO-V853-CAP-1

Reject wrong identities, changed bytes, missing producers, and malformed receipts.
Keep every outcome slot in the final artifact.

## REQ-V853-CAP-2: Preserve history

Keep V789 through V852 inputs read-only. Retain exactly 64 lineage entries.
Pin the V852 manifest and primary artifact. Preserve every earlier history reference.

### SCENARIO-V853-CAP-2

Reject changed manifest pins, lineage counts, task lists, and history generations.

## REQ-V853-CAP-3: Preserve honest science

Run this capstone for every upstream verdict.
Emit `blocked` when any upstream task is blocked, missing, or disqualified.
Keep owned readiness separate from external outcomes.
Retain Victris v54, MMLU audit, C2 cost, Rust parity, synthesis, and MuSR authority summaries.
Preserve nulls, claim limits, dependent cohorts, and label seals.
Freeze V854 continuation conditions. Infer no efficacy from qualification.

### SCENARIO-V853-CAP-3

External blocks never become partial results. Health failures never change readiness.

## REQ-V853-CAP-4: Gate owned work

Use `current_milestone_only_v1` for all readiness scores.
Check owned files and existing tests that import changed modules through AST inspection.
Require passing tests, lint, format, strict typing, spec coverage, and 100.0% owned statement coverage.
Use direct imports from defining modules. Admit clean and information-only verifier reports.
Reject warning and critical reports. Information flags can pass with exit code one.
Require strict row lint and cold replay on the final schema.

### SCENARIO-V853-CAP-4

Exercise all four verifier severities. Missing, failed, or unrun owned checks fail readiness.
Coverage has no excluded statements or missing owned files.

## REQ-V853-CAP-5: Seal compact claims

Call `scripts/publication_gate.py --json`. Preserve its G1 through G4 results.
Set `paper_ready` to their conjunction. List every unmet gate.
Keep primary JSON below 10,000,000 bytes. Move large claims to hashed sidecars.
Cold replay must reject changed sources and rehashed invented claims.

### SCENARIO-V853-CAP-5

Replay the primary outside the checkout. Reject checksum and reduction drift.

## REQ-V853-CAP-6: Report live execution

Initialize phase timings at runner entry. Flush timestamped phase and subprocess progress.
Emit heartbeats within 60 seconds. Stop measurement by 3300 seconds.
Publish within the 4800-second safety cap. Run bounded health checks after owned gates.
Record all health failures and timeouts within a 300-second budget.
Record seeds, checksums, runner identity, clocks, zero generated tokens, and no model load.
Treat timing as descriptive. Keep the external Victris 1000 ms reply gate.

### SCENARIO-V853-CAP-6

Retain subprocess output and kill timed-out process groups. Publish measured phase spans and clock references.
