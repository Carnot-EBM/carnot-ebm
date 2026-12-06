# V835 contract qualification (Exp9887)

Status: specified before implementation; qualification receipts are the completion record.

## REQ-REPORT-9887-AUTHORITY
Authenticate the activated V835 design and queue. Require exact embedded YAML bytes,
all 13 ordered tasks Exp9887–Exp9899, valid prompt formatting, upstream declared gate
fields, and exactly four correctly typed prior failure fields. Use AST import inspection.
Require zero pre-existing importers and no changed shared Python modules.

### SCENARIO-REPORT-9887-AUTHORITY
Reject changed bytes, task identities, prompts, missing declarations, forward or absent
upstreams, malformed gate objects, and missing or malformed prior failures.
Preserved V835 files can replace active names only with the same SHA256.

## REQ-REPORT-9887-RETENTION
Keep V780–V834 lineage in the V835 manifest. Read historical_contract_inputs.py as
AST only and assert its original SHA256. Authenticate Exp9886 and preserved V834
queue/design. Directly authenticate all seven retained assets and their runtime/head
sidecars, plus source, static, online and replay authorities. Never open evaluator labels.

### SCENARIO-REPORT-9887-RETENTION
Reject altered producer identity, readiness, sidecar bindings, runtime geometry,
capstone identity issues, dispositions, and retained source bytes.

## REQ-REPORT-9887-GATES
Set gate_policy=current_milestone_only_v1. Gate solely on owned current-code checks
and tests of every AST consumer. Require actual tests, 100.0 percent statement coverage
with zero exclusions, ruff, format, strict mypy, spec coverage, outside-checkout cold
replay, zero-severity adversarial verification, and strict verdict rows before promotion.
Publish exact experiment_id=9887 (integer), task_id=exp9887-contract,
milestone=2026.12.835. Every readiness score fails when any required check is absent
or fails. Bound historical E2E and the complete Python suite after gating; record all
health failures/timeouts with affects_gate=false. Health never changes readiness.

### SCENARIO-REPORT-9887-GATES
Missing, duplicate or failed receipts and incomplete/excluded coverage disqualify.
Cold replay authenticates inputs and receipts, recomputes claims and rejects tampering.
The real standalone CLI works outside the checkout without PYTHONPATH.

## REQ-REPORT-9887-MEASUREMENTS
Record durable task start/end UTC timestamps and adjacent disjoint monotonic phases:
launch, input_load, validation, compute, publication. Rehash manifest bytes on each
cached/uncached parse, return independent copies and report both measurements.
Timing and cache speed are measurements only and never affect readiness.

### SCENARIO-REPORT-9887-MEASUREMENTS
Reject malformed phase boundaries and stale cached content. Verify phase accounting
and parsed value equality without any wall-clock speed assertion.

## Validation
Owned tests: tests/python/test_v835_contract_9887.py. The runner records each check
and retains immutable logs in results/raw/experiment_9887_v835_contract/.
Applicable E2E-018/021 checks are the owned standalone replay and bounded historical
lifecycle/audit health tests. No model, hardware, science or inference claim is made.
