# V840 unconditional capstone reconciliation

## Requirements

- REQ-REPORT-9964-AUTHORITY: Authenticate all twelve upstream V840 artifacts
  against a sealed input manifest. Preserve V789–V839 (51 generations) as
  read-only byte references, accepting preserved paths only on matching hashes.
  Never import historical producers or modify their files.
- REQ-REPORT-9964-OUTCOMES: Emit all thirteen slots with exact integer
  experiment IDs 9952–9964, exact task IDs and milestone `2026.12.840`.
  Record missing, blocked, null, partial and disqualified evidence honestly;
  authentication and identity failures cannot establish administrative readiness.
- REQ-REPORT-9964-SCIENCE: Recompute stable G1–G4 using
  `scripts/publication_gate.py --json`. Emit g1–g4, paper_ready and unmet_gates
  separately from current_science_paper_ready. Keep scientific nulls unchanged.
  Preserve the retained V839 cohort, V840 shards, audit, shifted learning,
  cost, Rust parity and Victris measurements in authenticated sidecars.
- REQ-REPORT-9964-SYNTHESIS: Integrate Exp9963's eleven benchmark synthesis,
  random effects, regime stratification, leave-one-out sensitivity, transfer,
  online learning, certification boundaries and explicit scientific limitations.
  Missing cells remain unknown; descriptive pooling establishes no efficacy.
- REQ-REPORT-9964-GATES: Set gate_policy=current_milestone_only_v1. Readiness
  requires all executed owned checks and every existing test importing owned
  code: pytest, 100.0% statement coverage with zero exclusions, AST inventory,
  ruff check/format, strict mypy, spec coverage, outside-checkout replay,
  unified adversarial verification and strict verdict-row lint. Gates fail
  closed on absent checks. Repository health runs afterward with a time limit,
  reporting all failures/timeouts without affecting readiness or verdicts.
- REQ-REPORT-9964-PROFILE: Start the clock at runner entry; record append-only
  adjacent disjoint monotonic spans and measured manifest cache costs.
  Progress flushes before/after expensive work and at least every 60 seconds.
  Timing is descriptive except process safety and the external Victris budget.
  No model load, forward call or generated token occurs. Primary JSON is
  strictly below 10,000,000 bytes; bulky evidence has hashed sidecars.
- REQ-REPORT-9964-CONTINUATION: Freeze honest V841 reopening conditions,
  including disqualified cost inventory, external replication and heldout
  Victris play. Administrative readiness never upgrades scientific nulls.

## Scenarios

- SCENARIO-REPORT-9964-VERIFIER: Accept clean exit 0/max severity -1/no flags
  and info-only exit 1/max severity 0/info flags. Reject warnings, criticals,
  crashes, timeouts, missing reports and unloaded or malformed reports.
- SCENARIO-REPORT-9964-REPLAY: Cold replay authenticates receipts and rebuilds
  the reduction; rehashing invented claims cannot establish authenticity.
- SCENARIO-REPORT-9964-AUTHORITY: Reject manifest, producer and lineage drift;
  accept relocated byte-identical historical files and isolate cache copies.

## Verification

Owned tests: `tests/python/test_v840_capstone_9964.py`. Runner:
`JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9964_v840_capstone.py --date 20261208`.
The runner performs gating, bounded post-gate E2E/repository health, final
independent artifact checks and atomic publication. Conductor reconciles ops
and traceability after this task; prior milestones remain unchanged.
