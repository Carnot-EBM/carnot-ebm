# V850 capstone reconciliation

## Requirements

### REQ-V850-CAPSTONE-1
Reconcile all 14 task slots from Exp10089 through Exp10102.
Keep upstream blocks and disqualifications visible.
Use verdict_class blocked for external upstream failures.
Keep owned readiness separate from upstream science and repository health.

### REQ-V850-CAPSTONE-2
Check exact milestone, task ID, experiment ID, gate policy, and integer seed.
Record each missing or wrong producer field in identity_issues.
Authenticate source bytes with SHA256 receipts.
Preserve V789 through V849 as 61 read-only lineage entries.
Keep historical_contract_inputs.py and all V849 files unchanged.

### REQ-V850-CAPSTONE-3
Keep primary JSON strictly below 10,000,000 bytes.
Store large work tables in SHA256 sidecars.
Rebuild claims from authenticated sources during cold replay.
Reject changed bytes and rehashed claim changes.

### REQ-V850-CAPSTONE-4
Gate only owned code and tests that import owned code.
Find those tests through AST import checks.
Require 100.0 percent owned statement coverage without exclusions.
Require lint, format, strict types, spec links, cold replay, and artifact checks.
Use one verifier predicate for clean, info, warning, and critical reports.
Recompute stable G1 through G4 with publication_gate.py --json.
Keep publication results separate from owned readiness.
Run older tests after gates with a total 300 second limit.
Record every health failure and timeout without changing readiness.

### REQ-V850-CAPSTONE-5
Retain source nulls, rejected diagnostics, and measurement limits.
Keep native C2 service cost blocked until real execution succeeds.
Retain Data2txt parity for 27 item heads and three token heads only.
Require Summary parity for 28 item heads and four token heads in V851.
Select new unexposed authority, such as RAGTruth/QA or Qwen/ProcessBench.
Do not reopen exposed TEST180 labels to claim a win.
Do not infer missing 18-benchmark synthesis measurements.

### REQ-V850-CAPSTONE-6
Load no model and generate no tokens.
Emit exact runner identity, task clocks, phase timings, and seed 10102.
Initialize phase timings at runner entry.
Flush progress at each phase and around child calls.
Emit child heartbeats at least every 60 seconds.
Stop measurement by 3300 seconds within the 4800 second process limit.
Write outcomes even when upstream work fails.

## Scenarios

### SCENARIO-V850-CAPSTONE-1
Given all slots, retain all 14 exact identities and every source outcome.

### SCENARIO-V850-CAPSTONE-2
Given wrong identity or changed lineage, report each issue without changing source files.

### SCENARIO-V850-CAPSTONE-3
Given a compact artifact, replay outside the checkout and reject tampered claims.

### SCENARIO-V850-CAPSTONE-4
Given verifier severities -1, 0, 1, and 2, accept only clean and info reports.

### SCENARIO-V850-CAPSTONE-5
Given blocked cost or synthesis, preserve blocks and freeze honest V851 boundaries.

### SCENARIO-V850-CAPSTONE-6
Given failed health tests, publish the same owned readiness and keep their receipts.

## Implementation status

Implementation is complete. All 67 owned tests pass.
The result artifact records owned coverage, gate receipts, cold replay, and bounded health results.
