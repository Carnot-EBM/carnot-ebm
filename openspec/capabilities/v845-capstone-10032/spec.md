# V845 unconditional capstone reconciliation

## REQ-REPORT-10032-AUTHORITY
Pin the input manifest and all thirteen V845 producers by SHA256. Require exact
milestone 2026.12.845, task ID, integer experiment ID, integer seed, and
current_milestone_only_v1 policy. Record identity mismatches in both identity
and authentication issues. Preserve V789 through V844 bytes and 56 lineage slots.

## REQ-REPORT-10032-OUTCOMES
Reconcile all fourteen slots without an upstream gate. Preserve positive, null,
blocked, missing, and disqualified results. Any missing, blocked, or disqualified
upstream outcome makes the capstone blocked. Never emit partial. No local
readiness score or repository health result establishes scientific efficacy.

## REQ-REPORT-10032-SCIENCE
Emit source-bound TruthfulQA cohort/shards, science, causal pad/cost, Rust parity,
fourteen-benchmark synthesis, shifted-learning, and Victris summaries. Keep null
measurements and limitations. Rejected evidence cannot supply measurements.
Freeze explicit V846 reopen conditions; never retry an honest null as a win.
Compute stable G1-G4 only with scripts/publication_gate.py --json.
Keep the primary JSON strictly below 10000000 bytes using hashed sidecars.

## REQ-REPORT-10032-GATES
Gate only owned code and AST-discovered importing tests. Require real owned
pytest, 100.0 percent statements with no exclusions, importer inventory, ruff,
format, strict mypy, spec coverage, outside-checkout replay, unified adversarial
verification, and strict row consistency before canonical publication.
Run the full Python suite once after gates with a timeout. Record every failure
and timeout in health_run with affects_gate=false.

## REQ-REPORT-10032-PROFILE
Start the clock at runner entry. Record runner identity, UTC start/end, wall time,
a hashed clock receipt, and append-only adjacent monotonic spans for launch,
input_load, compute, owned_gates, cold_replay, artifact_gates, health_run,
and publication. Timing is descriptive. Stop measurement by 3300 seconds,
verification by 4500 seconds, and publication by 4800 seconds.
Print flushed progress at every phase and around long subprocesses.

## SCENARIO-REPORT-10032-VERIFIER
A clean report (severity -1, exit 0, empty flags) passes. An info-only report
(severity 0, exit 1, all flags info) passes. Warnings and critical reports fail.
Timeouts, malformed reports, and nonzero warning/critical counts fail closed.

## SCENARIO-REPORT-10032-REPLAY
Cold replay authenticates receipts and rebuilds source claims. Changed producer
bytes fail authentication. Rehashed invented aggregates still fail reduction.

## SCENARIO-REPORT-10032-IDENTITY
Artifact and every row expose exact milestone, task ID, integer experiment ID,
integer seed and policy. Artifact checksum is reproducible SHA256. Equal-looking
floats and booleans are rejected. Missing diagnostics never impersonate producers.
