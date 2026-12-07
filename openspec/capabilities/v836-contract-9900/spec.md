# V836 contract qualification (Exp9900)

## REQ-REPORT-9900-AUTHORITY

Authenticate the active 2026.12.836 queue and its design with SHA256 pins.
The embedded YAML must match the active queue byte for byte. Check all thirteen
ordered tasks, Exp9900 through Exp9912, complete task objects, prompt formatting,
four-field prior failures, and each structured gate against its upstream artifact
field declaration. Use AST inspection to identify imports without executing old
modules. No pre-existing Python file may change or import the V836 modules.

### SCENARIO-REPORT-9900-AUTHORITY

Reject whitespace drift, changed task objects, malformed braces, missing failure
fields, forward gates, invented fields, invalid gate operators, and shared edits.
Historical queue paths may move to authenticated preserved files after rollover.

## REQ-REPORT-9900-RETENTION

Keep V780 through V835 lineage in the V836 JSON manifest. Extend the authenticated
V835 manifest without changing its historical entries. Read the historical module
as AST data only and verify its unchanged hash. Authenticate and privately retain
Exp9774, Exp9799, Exp9812, Exp9825, Exp9838, Exp9868, Exp9881, and Exp9894 with
their runtime or fitted-head operands. Authenticate Exp9899, the preserved V835
design and queue, contract inputs, capstone inputs, and operational retrospective.
Retain source, static method, online method, and replay authorities. Evaluator
labels remain sealed, including to hash readers.

### SCENARIO-REPORT-9900-RETENTION

Reject altered identities, readiness fields, runtime geometry, fitted-head
bindings, capstone dispositions, and private sidecar bytes. Check all thirteen
V835 capstone identities. Preserve honest null results as null results.

## REQ-REPORT-9900-GATES

Use gate_policy=current_milestone_only_v1 on artifacts with readiness scores.
Only current milestone code checks determine readiness and verdicts. Require
owned pytest, zero-exclusion 100 percent statement coverage on all three new
Python files, AST import checks, ruff checks, ruff format, strict mypy, spec
coverage, outside-checkout cold replay, zero-severity adversarial verification,
and strict verdict row consistency before canonical publication. Check exact
integer experiment_id=9900, task_id=exp9900-contract, and milestone=2026.12.836
in owned tests before publication. Missing or failed checks disqualify all scores.

### SCENARIO-REPORT-9900-GATES

Reject missing, duplicate, failed, fabricated coverage, or excluded statements.
Reauthenticate operands and reconstruct the full artifact in a fresh process.
Run applicable historical E2E tests and the full Python suite once with process
timeouts after owned gates. Record commands, failures, timeouts, passed checks,
and elapsed time in health_run with affects_gate=false. Health never changes
readiness. Publish only candidate bytes accepted by all final validators.

## REQ-REPORT-9900-MEASUREMENTS

Record durable UTC and monotonic task timestamps. Measure disjoint adjacent
launch, input_load, validation, compute, and publication intervals. Profile
cached and uncached manifest parsing with complete-byte hash validation on each
access and independent returned objects. Timing and profiling are measurements;
neither affects a gate. Emit flushed progress at every phase and around child
processes, with a heartbeat during long calls.

### SCENARIO-REPORT-9900-MEASUREMENTS

Reject malformed phase boundaries and cache content drift. Test independent
cache results and equal parsed values without asserting elapsed speed.
