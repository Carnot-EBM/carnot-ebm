# V840 contract qualification (Exp9952)

## REQ-REPORT-9952-AUTHORITY
Authenticate the active V840 design and queue with SHA256 and byte-for-byte
embedded YAML parity. Require thirteen ordered tasks Exp9952–Exp9964, complete
object digests, valid prompt braces, four-field prior failures, and declared
upstream gates. Use AST import inspection. Leave every pre-existing Python
module, including historical_contract_inputs.py, unchanged.

## REQ-REPORT-9952-RETENTION
Keep V780–V839 lineage data in the V840 manifest. Authenticate preserved V839
design, queue, contract/capstone inputs, Exp9951 and its operational retro.
Directly retain all twelve passed assets: Exp9774 runtime, unopened Exp9940
MMLU-Pro cohort, and ten transfer head authorities Exp9799–Exp9933. Authenticate
runtime, roster, seal, heads, and method sidecars. Bind evaluator label pins
through the authenticated producer without opening or hashing evaluator labels;
record label_access_count=0. Exp9942–Exp9944 remain diagnostic-only and supply no
readiness authority.

## REQ-REPORT-9952-GATES
Use current_milestone_only_v1. Require nonempty complete current-code checks:
owned tests and all importing tests, 100.0% statement coverage with zero
exclusions, ruff check/format, strict mypy, spec coverage, AST import inspection,
outside-checkout cold replay, adversarial JSON, and strict verdict rows.
The unified verifier passes exactly when not timed out, exit_code is 0 or 1,
reports is nonempty, each report is loaded with max_severity <= 0, and every flag
has severity info. Accept clean max_severity=-1/exit0 and info-only
max_severity=0/exit1. Fail closed on warning, critical, crash, timeout, or malformed
reports. Publish integer experiment_id=9952, task_id=exp9952-contract, milestone
2026.12.840. Run bounded full repository and applicable historical E2E health
checks after gates; record all failures/timeouts with affects_gate=false.
Health results and wall-clock measurements never determine readiness.

## REQ-REPORT-9952-MEASUREMENTS
Start the execution clock at runner entry. Append disjoint adjacent monotonic
phase spans in order; authenticate the phase log. Profile uncached and
content-hash-validated cached parsing with defensive copies. Report timing only.

## Scenarios
- SCENARIO-REPORT-9952-AUTHORITY: byte, task, prompt, failure and gate mutations fail.
- SCENARIO-REPORT-9952-RETENTION: substituted operands and diagnostic promotion fail.
- SCENARIO-REPORT-9952-GATES: missing checks/coverage fail; old health cannot gate.
- SCENARIO-REPORT-9952-MEASUREMENTS: cache drift and malformed clocks fail.
