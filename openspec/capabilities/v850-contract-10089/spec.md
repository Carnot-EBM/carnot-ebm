# V850 contract qualification

## Requirements

- REQ-V850-CONTRACT-1: Authenticate roadmap bytes and fourteen ordered tasks for milestone 2026.12.850.
  Require Exp10089 through Exp10102. Check each gate against its earlier producer's required fields.
  Check the task table, prompt format, and prior failure records.
- REQ-V850-CONTRACT-2: Isolate V780 through V849 inputs in the V850 manifest.
  Retain three runtimes and seventeen passed transfer head authorities.
  Retain seventeen sealed audits and all required V849 scientific assets.
  Retain Exp10076 cohort, Exp10079 Rust closure, Exp10083 admission, Exp10085 online, and Exp10087 synthesis.
  Retain Exp10077 Victris and Exp10088 lineage. Preserve older diagnostics without readiness authority.
  Keep evaluator labels sealed. Keep all shared modules unchanged.
- REQ-V850-CONTRACT-3: Gate only owned code and tests that import changed modules.
  Bind the importer inventory to the inspected checkout.
  Require all checks and 100.0 percent owned statement coverage with zero exclusions.
  Require ruff, strict mypy, spec coverage, cold replay, adversarial verification, and strict row checks.
  Accept clean and info reports. Reject warnings, critical flags, crashes, and absent reports.
  Use current_milestone_only_v1 for every readiness artifact.
- REQ-V850-CONTRACT-4: Start phase measurements at runner entry. Record UTC timestamps and adjacent monotonic spans.
  Flush progress at each boundary. Keep subprocess heartbeats within sixty seconds.
  Report timing without readiness gates. Rehash each manifest read.
- REQ-V850-CONTRACT-5: Publish stable checked bytes with experiment 10089 and task exp10089-contract.
  Use milestone 2026.12.850, integer seed 10089, and a SHA256 checksum.
  Include all required fields, full task objects, per-unit rows, receipts, and measured coverage.
  Keep primary JSON below ten million bytes. Import helpers from their defining modules.
  Support replay outside the checkout.
- REQ-V850-CONTRACT-6: Run bounded repository health checks after owned gates.
  Run the Python suite once. Bound total health work to three hundred seconds.
  Record every failure and timeout. Health results cannot change verdicts or readiness scores.

## Scenarios

- SCENARIO-V850-CONTRACT-1: Reject changed bytes, task order, fields, gates, prompts, and prior failure records.
  Authenticate the active queue and byte-identical embedded design YAML.
  Accept pinned prompt literals. Reject malformed braces and unknown placeholders.
- SCENARIO-V850-CONTRACT-2: Reject changed retained hashes, identities, readiness fields, runtime geometry, and sidecar bindings.
  Authenticate all twenty direct assets. Preserve seventeen audit verdicts, including null results.
  Preserve diagnostics without treating blocked results as passed science.
- SCENARIO-V850-CONTRACT-3: Reject missing checks and incomplete coverage.
  Test verifier severities -1, 0, 1, and 2. Assert 100.0 percent owned statement coverage.
- SCENARIO-V850-CONTRACT-4: Reject invalid phase spans. Return independent cached values and reject content drift.
- SCENARIO-V850-CONTRACT-5: Replay outside the checkout. Reject changed claims and publication candidates.
  Assert exact artifact identity, primary size, and direct helper imports.
- SCENARIO-V850-CONTRACT-6: Record health failures and timeouts. Keep all readiness scores unchanged.

## Validation

Run owned pytest with coverage, AST importer checks, ruff, strict mypy, and spec coverage.
Run outside-checkout replay, adversarial_verify.py --json, and verdict_row_consistency_lint.py --strict.
Run E2E-018 and E2E-021 in bounded post-gate health work. Run the full Python suite once.
