# V845 contract qualification (Exp10019)

## Requirements

- REQ-REPORT-10019-AUTHORITY: Authenticate the active V845 queue, or the next queue before activation, and its full embedded YAML bytes. Require milestone 2026.12.845, 14 ordered tasks Exp10019 through Exp10032, complete task objects, structured backward gates with declared integer readiness fields, valid prompts, and prior_failures records. Isolate V780 through V844 lineage in the V845 manifest. Leave every pre-existing Python module unchanged and check historical_contract_inputs.py by SHA256 and git diff.
- REQ-REPORT-10019-RETENTION: Authenticate and independently retain both qualified runtimes (Exp9774 and Exp9981) and all thirteen transfer head producers (Exp10012, Exp9987, Exp9958, Exp9933, Exp9920, Exp9907, Exp9894, Exp9881, Exp9868, Exp9838, Exp9825, Exp9812, Exp9799), including their pinned head sidecars. Retain thirteen sealed audit JSONs (Exp9801 through Exp10014), Exp10017 synthesis and Exp10018 capstone in sealed_thirteen_audit_references. Do not open evaluator_labels.json.
- REQ-REPORT-10019-GATES: Set gate_policy=current_milestone_only_v1. Readiness requires all current owned tests and AST importers, 100.0 percent measured owned statement coverage with zero exclusions, ruff check and format, strict mypy, spec coverage, outside-checkout replay, adversarial verification, and strict row lint. Missing checks fail. Unified verifier accepts clean and info-only reports, and rejects warnings, critical findings, crashes, and missing evidence. Historical health never changes readiness. Record ran, passed, failed, timeouts, receipts and wall_time_s for a bounded post-gate full Python suite and applicable E2E health run.
- REQ-REPORT-10019-MEASUREMENTS: Start the monotonic clock at runner entry. Record append-only adjacent disjoint launch, input_load, compute, owned_gates, cold_replay, artifact_gates, health_run and publication phases, UTC task timestamps, clock reference and runner identity. Timing is measurement only. Emit flushed progress at phase boundaries and child-process heartbeats.
- REQ-REPORT-10019-PUBLICATION: Publish only a validated, stable candidate under the exact task path. Preserve historical siblings. Require integer experiment_id=10019, random_seed=10019, task_id=exp10019-contract, milestone=2026.12.845, SHA256 reproducibility checksum, explicit no-model substrate, all readiness fields, full_task_objects, rows, per_unit_rows, owned_statement_coverage and gate_check_summary. Cold replay reauthenticates operands and recomputes the result.

## Scenarios

- SCENARIO-REPORT-10019-AUTHORITY: Queue byte, order, milestone, count, field, gate, prompt, failure-record and design-table mutations fail. Pinned archives support later rollover; next-queue fallback supports pre-activation.
- SCENARIO-REPORT-10019-RETENTION: Changed producer identities, readiness metadata, runtime geometry, head bindings and sealed audit identities fail authentication or qualification. All fifteen assets and fifteen audit/lineage references remain direct and pinned.
- SCENARIO-REPORT-10019-GATES: Missing, duplicate or failed checks and missing or excluded statements disqualify all readiness scores. Clean verifier and info-only verifier pass; warning and critical reports fail. Outside-checkout cold replay accepts original evidence and rejects altered reduction.
- SCENARIO-REPORT-10019-MEASUREMENTS: Invalid or rewritten phase clocks fail. Manifest cache returns independent values and rehashes bytes. Tests do not assert elapsed-time limits.
- SCENARIO-REPORT-10019-PUBLICATION: Identity-conflicting, rejected or changed candidates cannot overwrite the primary or any historical sibling.

## Validation

Run the owned tests with Coverage.py and no exclusions, AST importer inventory, ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py --json and scripts/verdict_row_consistency_lint.py --strict. Run applicable E2E-018/021 lifecycle checks and .venv/bin/pytest tests/python -q as bounded post-gate repository health. Operations and traceability reconciliation belongs to the conductor.
