# V841 unconditional capstone reconciliation

## Requirements

- REQ-REPORT-9978-AUTHORITY: Authenticate thirteen upstream slots and the
  capstone's own reduction, yielding fourteen exact integer experiment IDs
  9965–9978, exact task IDs and milestone `2026.12.841`. Seal inputs by SHA256.
  Preserve V789–V840 (52 milestones) read-only with hash-checked relocations.
  Report identity and authentication issues; absent evidence remains absent.
- REQ-REPORT-9978-OUTCOMES: Preserve producer nulls and external blocks.
  An external upstream block or absent producer makes reconciliation blocked,
  never partial. Clean administrative reconciliation may be positive without
  establishing scientific success. Invalid identities disqualify claims.
- REQ-REPORT-9978-SCIENCE: Recompute stable G1–G4 with publication_gate.py
  --json. Preserve Exp9967 L_pad=1024 runtime qualification and Exp9975's
  intended twelve-benchmark Mycelium k=3 synthesis (N=3,500), distinguishing
  intended counts from authenticated observed measurements. Retain cohort,
  shards, ACL audit, shifted learning, complete cost, Rust parity and Victris
  evidence in hashed sidecars. Freeze explicit V842 reopening conditions.
- REQ-REPORT-9978-GATES: Readiness depends exclusively on executed owned
  checks and every AST-discovered existing importing test under
  gate_policy=current_milestone_only_v1. Require pytest, 100.0% owned statement
  coverage with no exclusions, ruff, format, strict mypy with direct defining
  imports, spec coverage, cold replay, adversarial verification and row lint.
  Missing checks fail closed. Run bounded repository health afterward (total
  <=600 seconds), recording failures and timeouts without changing any gate,
  verdict or score. Older failures must not be repaired by this task.
- REQ-REPORT-9978-PROFILE: Start monotonic clocks at runner entry, append
  adjacent disjoint phase spans, flush phase progress and subprocess heartbeats
  at least every 60 seconds. Measurements never gate except process safety and
  the external Victris 1000 ms budget. No model load or inference occurs.
  Every artifact reports target_model provenance. Keep primary JSON strictly
  below 10,000,000 bytes; externalize bulky evidence with SHA256 references.

## Scenarios

- SCENARIO-REPORT-9978-VERIFIER: Accept clean severity -1 and info-only
  severity 0 iff not timed out, loaded, exit code 0 or 1, warning_count and
  critical_count zero and every flag info. Reject warnings (1), criticals (2),
  malformed or unloaded reports, and process failures.
- SCENARIO-REPORT-9978-REPLAY: Rebuild the deterministic reduction from sealed
  sources outside the checkout. Reject rehashed invented claims, edited
  receipts, coverage drift and historical byte drift; accept byte-identical
  preserved design and queue relocations.

## Verification

Owned tests: tests/python/test_v841_capstone_9978.py. Runner:
`JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9978_v841_capstone.py --date 20261208`.
The conductor owns ops/status/changelog/traceability reconciliation afterward.
