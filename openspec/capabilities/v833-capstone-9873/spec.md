# V833 capstone (Exp9873)

## REQ-REPORT-9873-AUTHORITY
The capstone MUST assert milestone == "2026.12.833", authenticate the exact
V832 capstone, manifest, preserved design, queue, retro and V789–V832 lineage
without changing historical files or importing historical producers. Relocation
aliases MUST preserve original content hashes across roadmap rollover.

## REQ-REPORT-9873-OUTCOMES
Reconcile exactly thirteen slots Exp9861–Exp9873 from pinned on-disk evidence.
Record reported identities and verdicts, missing/null/blocked/disqualified evidence,
and identity defects without promoting them to scientific success. Successful
reconciliation MUST be positive regardless of external upstream outcomes.

## REQ-REPORT-9873-GATES
Readiness depends only on executed checks of owned code and existing AST test
importers: pytest, 100.0% statements with zero exclusions, ruff, format, strict
mypy, spec coverage, outside-checkout replay, adversarial max_severity==0 and
strict row lint. Stable G1–G4 are recomputed with publication_gate.py --json;
report unmet_gates. Readiness artifacts carry current_milestone_only_v1.
Run bounded post-gate repository health, record ran/passed/failed/timeouts and
wall_time_s with affects_gate=false. Historical health never changes readiness.

## REQ-REPORT-9873-PROFILE
Measure disjoint monotonic launch, input_load, validation, compute, publication
spans and record boundaries. Profile cold and warm manifest parsing on identical
content while validating hashes on every lookup. Timing never gates readiness.

## REQ-REPORT-9873-CONTINUATION
Freeze V834 boundaries from actual PRMBench_Preview audit, shifted learning,
service cost, independent Rust parity and fixture-only Victris v34 evidence.
Preserve scientific nulls and GAP-ORACLE-DISTINCT; never retry a null as a win.
Keep primary JSON strictly below 10 MB using authenticated JSON sidecars.

## Scenarios
- SCENARIO-REPORT-9873-DRIFT: modified bytes, rehashed claims, stale manifests,
  oversized primaries, and forged receipts fail closed.
- SCENARIO-REPORT-9873-RELOCATION: a byte-identical preserved alias survives rollover.
- SCENARIO-REPORT-9873-HONESTY: upstream failures and identity defects remain
  diagnostic while the completed reconciliation is positive.
- SCENARIO-REPORT-9873-REPLAY: private publication and cold replay authenticate
  code, inputs, sidecars, validation logs and coverage data.
- SCENARIO-REPORT-9873-PROFILE: cold/warm cache lookups validate content hashes;
  phase intervals are adjacent and non-overlapping without speed assertions.
