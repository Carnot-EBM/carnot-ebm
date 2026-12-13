# V855 long summary admission

## REQ-V855-SUMMLONG-ADMIT-1
Authenticate Exp10153, Exp10161, and Exp10162 with fixed SHA256 pins.
Bind both shards to the public roster and role seal.
Reject private paths before any hash or read.
Never open evaluator_vault.json. Keep label_access_count at zero.

### SCENARIO-V855-SUMMLONG-ADMIT-1
Accept authenticated public receipts. Reject changed hashes, seals, sources, and private path aliases.

## REQ-V855-SUMMLONG-ADMIT-2
Admit exactly 600 unique document IDs in sealed order.
Require TRAIN240, CAL180, and TEST180 counts of 240, 180, and 180.
Check token spans, byte spans, shard boundaries, and conditional lengths above 512 tokens.

### SCENARIO-V855-SUMMLONG-ADMIT-2
Accept both complete shards. Reject duplicate IDs, wrong roles, short inputs, and broken spans.

## REQ-V855-SUMMLONG-ADMIT-3
Cold-recompute all 60 raw float32 pairs with independent float64 reducers.
Require maximum absolute difference at most 1e-12.
Derive HalluField, Fes proxies, TECP, top-five rank gaps, SHIFT-JEV, and thermodynamic decoupling.
Use fixed teacher-forced paths. Measure no detector accuracy or physical energy.
Define decoupling gaps as conditional minus unconditional entropy and internal energy at temperature one.

### SCENARIO-V855-SUMMLONG-ADMIT-3
Check every retained pair. Reject raw, temperature, entropy, margin, and decoupling drift.

## REQ-V855-SUMMLONG-ADMIT-4
Publish SHA256-hashed feature views and raw audit sidecars.
Keep the primary JSON below 10 MB. Include rows and per_unit_rows.
Replay must rebuild semantic contents and reject freshly rehashed false claims.

### SCENARIO-V855-SUMMLONG-ADMIT-4
Replay valid evidence. Reject changed counts, views, code hashes, and missing or invalid duration_s.

## REQ-V855-SUMMLONG-ADMIT-5
Use current_milestone_only_v1 gates for owned files and direct AST consumers.
Require passing tests, lint, strict types, spec checks, strict row lint, and cold replay.
Require 100.0 percent owned statement coverage with no excluded statements.
Accept clean and info-only verifier reports. Reject warning and critical reports.
Require positive finite float duration_s, integer seed 10163, and a SHA256 reproducibility checksum.
Use milestone 2026.12.855 and task exp10163-summ-long-admission.
Run repository health checks after gates with a 120-second cap.
Record all observed health failures and timeouts. Health never changes readiness.

### SCENARIO-V855-SUMMLONG-ADMIT-5
Test all four verifier severities, missing-duration rejection, exact identity, and health isolation.

## REQ-V855-SUMMLONG-ADMIT-6
Initialize phase timings at runner entry. Flush timestamped progress at each phase and subprocess boundary.
Emit heartbeats at intervals no longer than 60 seconds.
Stop measurement by 3300 seconds. Keep publication within the 4800-second safety cap.
Report timing without latency assertions. Load no model and generate no tokens.

### SCENARIO-V855-SUMMLONG-ADMIT-6
Exercise runner publication, standalone replay, heartbeat, and failed gate paths.
