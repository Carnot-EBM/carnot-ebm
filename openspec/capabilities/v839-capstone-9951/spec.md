# V839 unconditional capstone reconciliation (Exp9951)

## Requirements

- REQ-REPORT-9951-AUTHORITY: Freeze hashed V839 inputs and the 50 generations V789–V838. Authenticate each present producer and all lineage anchors without editing historical files; preserved paths and matching-byte relocations remain valid after rollover. A pinned absence is an explicit missing outcome, never authenticated producer evidence. Authenticate conductor blocker receipts separately without inventing producer identities.
- REQ-REPORT-9951-OUTCOMES: Always reduce Exp9939–Exp9951 in order. Every slot has exact integer experiment_id, contract task_id and milestone 2026.12.839; present producers require those exact identities and current_milestone_only_v1. Preserve disqualified, blocked, missing and null dispositions and reported identities. Never infer scientific success from readiness.
- REQ-REPORT-9951-SCIENCE: Recompute G1–G4 using scripts/publication_gate.py --json and expose g1..g4, paper_ready and unmet_gates independently of administrative readiness. Preserve MMLU-Pro cohort/shards, science, shifted learning, cost, Rust parity and Victris evidence in hashed sidecars. Missing science cannot establish current_science_paper_ready.
- REQ-REPORT-9951-GATES: Gate only executed checks of the three V839 production files and every test importing them. Require 100.0% statement coverage with zero exclusions, ruff, formatting, strict mypy, spec coverage, outside-checkout cold replay, adversarial exit0/flagged_count0/all max_severity<=0 and strict row consistency. Missing checks fail closed. Run the full Python suite and applicable historical E2E checks once afterwards with safety timeouts; health_run records commands, logs, failures and timeouts and affects_gate=false.
- REQ-REPORT-9951-PROFILE: Start the clock at runner entry and append adjacent disjoint monotonic phase spans; never use file mtime or backdate. Report cache measurements without speed claims. Stop measurement by 3300 seconds, finish validation by 4500 and publication by 4800. Flush progress at every boundary and at most 60 seconds apart during subprocesses.
- REQ-REPORT-9951-CONTINUATION: Freeze V840 continuation decisions with target_milestone=2026.12.840, source dispositions and explicit reopen conditions. No retried null becomes a win. No inference or model loading occurs.
- REQ-REPORT-9951-SIZE: Atomically publish a primary strictly below 10,000,000 bytes with content-hashed evidence and validation receipts, reproducibility checksum and exact Exp9951 identity asserted in an owned unit test before publication.

## Scenarios

- SCENARIO-REPORT-9951-REPLAY: Cold replay authenticates evidence, logs, coverage data, runner clock and the frozen publication snapshot, rebuilds every claim, and rejects rehashed claim or receipt edits.
- SCENARIO-REPORT-9951-AUTHORITY: Missing slots, malformed producers, altered hashes, identity type drift, relocated matching bytes and cache mutation cannot silently authenticate invented claims.
- SCENARIO-REPORT-9951-VERIFIER: The clean max_severity=-1 sentinel is accepted; nonzero exit, flagged_count>0, unloaded or positive-severity reports fail.

## Verification

Owned tests: tests/python/test_v839_capstone_9951.py. Runner: scripts/experiments/experiment_9951_v839_capstone.py --date 20261208. Historical E2E-018/020/021 and V838 reference tests are bounded post-gate health only. Operator stop rule delegates ops and BMAD reconciliation to the conductor.
