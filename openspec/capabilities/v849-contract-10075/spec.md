# V849 contract qualification

## Requirements

- REQ-V849-CONTRACT-1: Authenticate roadmap bytes and all fourteen ordered tasks for milestone 2026.12.849.
  Require Exp10075 through Exp10088. Check each gate against its earlier producer's required fields.
  Check the task table, prompt format, and prior failure records.
- REQ-V849-CONTRACT-2: Isolate V780 through V848 inputs in the V849 manifest.
  Retain both runtimes and all sixteen passed transfer head authorities.
  Retain sixteen sealed audits and all passed V848 scientific assets.
  Retain Exp10064 factorial, Exp10065 cost, Exp10068 admission, Exp10070 online, and Exp10073 synthesis.
  Retain Exp10063 Victris and Exp10074 lineage. Keep Exp10072 strictly diagnostic-only.
  Keep evaluator labels sealed. Keep Exp10048 and Exp10050 through Exp10059 as diagnostics without readiness authority.
  Keep all shared modules unchanged.
- REQ-V849-CONTRACT-3: Gate only owned code and tests that import changed modules.
  Bind the importer inventory to the inspected checkout recorded in the work receipt.
  Require all checks and 100.0 percent owned statement coverage with zero exclusions.
  Require ruff, strict mypy, spec coverage, cold replay, adversarial verification, and strict row checks.
  Accept clean and info reports. Reject warnings, critical flags, crashes, and absent reports.
  Use current_milestone_only_v1 for every readiness artifact.
- REQ-V849-CONTRACT-4: Start phase measurements at runner entry. Record UTC timestamps and adjacent monotonic spans.
  Flush progress at each boundary. Keep subprocess heartbeats within sixty seconds.
  Report timing without readiness gates. Rehash each manifest read.
- REQ-V849-CONTRACT-5: Publish stable checked bytes with experiment 10075 and task exp10075-contract.
  Use milestone 2026.12.849, integer seed 10075, and a SHA256 checksum.
  Include all required fields, full task objects, per-unit rows, receipts, and measured coverage.
  Import helpers from their defining modules. Support replay outside the checkout.
- REQ-V849-CONTRACT-6: Run bounded repository health checks after owned gates.
  Run the Python suite once. Bound total health work to three hundred seconds.
  Record every failure and timeout. Health results cannot change verdicts or readiness scores.

## Scenarios

- SCENARIO-V849-CONTRACT-1: Reject changed bytes, task order, task fields, gates, prompts, and prior failure records.
  Authenticate the current brace-escaped queue and byte-identical embedded design YAML.
  Validate pinned JSON prompt literals in either raw or already escaped form without double escaping.
  Reject malformed brace nesting and unknown placeholders; preserve existing prompt edits.
- SCENARIO-V849-CONTRACT-2: Reject changed retained hashes, identities, readiness fields, and sidecar bindings.
  Authenticate all eighteen direct assets. Preserve all sixteen audit verdicts, including null results.
  Preserve diagnostic references without treating blocked results as passed science.
- SCENARIO-V849-CONTRACT-3: Reject missing checks and incomplete coverage.
  Test verifier severities -1, 0, 1, and 2. Assert measured owned coverage equals 100.0 percent.
- SCENARIO-V849-CONTRACT-4: Reject invalid phase spans. Return independent cached values and reject content drift.
- SCENARIO-V849-CONTRACT-5: Replay in a fresh process outside the checkout. Reject changed claims and publication candidates.
  Assert exact artifact identity and direct helper imports.
- SCENARIO-V849-CONTRACT-6: Record health failures and timeouts. Keep all readiness scores unchanged.

## Validation

Run owned pytest with coverage, AST importer checks, ruff check and format, strict mypy, and spec coverage.
Run outside-checkout replay, adversarial_verify.py --json, and verdict_row_consistency_lint.py --strict.
Run E2E-018 and E2E-021 in bounded post-gate health work. Run the full Python suite once.

