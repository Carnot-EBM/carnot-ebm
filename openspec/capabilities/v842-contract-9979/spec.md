# V842 contract qualification (Exp9979)

## REQ-REPORT-9979-AUTHORITY
Authenticate SHA256 pins and exact embedded YAML bytes against the active queue,
or preserved V842 copies after rollover. Require milestone 2026.12.842 and the
fourteen ordered task objects Exp9979–Exp9992, prompt formatting, prior-failure
schemas, and structured backward gated_on declarations. Isolate V780–V841 in
v842-contract-inputs.json; never change historical_contract_inputs.py or older code.

## REQ-REPORT-9979-RETENTION
Directly authenticate all twelve passed scientific assets Exp9774, Exp9958,
Exp9933, Exp9920, Exp9907, Exp9894, Exp9881, Exp9868, Exp9838, Exp9825,
Exp9812 and Exp9799, their producer-bound sidecars, V840 Exp9963/Exp9964 and
V841 Exp9965/Exp9968/Exp9978. Retain recorded verdicts without promoting them.
Keep Exp9961 disqualified and Exp9966 blocked strictly diagnostic-only. Never
open evaluator labels, including for hashing. Authenticate preserved V841 design,
queue, contract inputs, capstone inputs and operational retro.

## REQ-REPORT-9979-GATES
Use current_milestone_only_v1. Readiness requires nonempty current-code checks,
all AST-discovered importing tests, 100.0% owned statement coverage with no
exclusions, ruff check/format, strict mypy using direct defining-module imports,
spec coverage, cold replay outside the checkout, adversarial verification and
strict row lint. Unified verifier_check passes iff not timed_out, exit_code in
(0, 1), reports nonempty and each loaded, max_severity <= 0, warning_count == 0,
critical_count == 0 and every flag severity is info. Clean -1 and info-only 0
pass; warning 1, critical 2, malformed and missing evidence fail closed.
Record exact experiment_id=9979, task_id=exp9979-contract, milestone=2026.12.842,
all requested readiness scores, provenance, verdict_class, honest_verdict,
rows, per_unit_rows, coverage and gate_check_summary. Health never changes scores.

## REQ-REPORT-9979-MEASUREMENTS
Initialize monotonic clocks and flush progress at runner entry. Append adjacent,
immutable spans for launch, input_load, compute, owned_gates, cold_replay,
artifact_gates, health_run and publication. Emit authenticated task_clock_reference,
started_at_utc, ended_at_utc, wall_time_s, runner_identity and phase_timing_basis.
Wall times are measurements only. Run bounded repository pytest and applicable
historical E2E checks after all gates, cap <=600s, retaining commands, streams,
every failure and timeout. Flush phase and subprocess boundaries and heartbeats.

## Scenarios
- SCENARIO-REPORT-9979-AUTHORITY: rollover succeeds; byte/object/gate tampering fails.
- SCENARIO-REPORT-9979-RETENTION: sidecar substitution and diagnostic promotion fail.
- SCENARIO-REPORT-9979-GATES: missing checks/coverage fail; health cannot change gates.
- SCENARIO-REPORT-9979-MEASUREMENTS: append-only clocks and cache drift are checked.

## Implementation status
V842-owned contract, evidence, runner, manifest and tests qualify the artifact.
The conductor reconciles ops and traceability after this task exits.
