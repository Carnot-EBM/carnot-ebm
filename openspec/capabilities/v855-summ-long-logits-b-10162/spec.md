# V855 Summarization Long Shard B

## REQ-V855-SUMMLONG-B-1: Sealed public inputs
Use pinned Exp10153 authority and Exp10078 C2 runtime evidence.
Require the last 300 of 600 unique documents, with CAL180 and TEST180 roles.
Require conditional lengths above 512 and at most 1022 tokens.
Reject private fields, changed spans, and evaluator paths before access.
Keep the evaluator vault closed. Read no labels.

### SCENARIO-V855-SUMMLONG-B-1
Accept the sealed shard. Reject changed hashes, roles, spans, labels, and runtime settings.

## REQ-V855-SUMMLONG-B-2: Exact live collection
Acquire one exclusive GPU1 lease. Clear recurrent memory before each padded C2 pass.
Run 600 teacher-forced shard forwards and two fresh spot checks. Generate zero tokens.
Stamp telemetry with milestone 2026.12.855 and the exact task identity.

### SCENARIO-V855-SUMMLONG-B-2
Require 602 forwards and zero spot error. Release resources after success and failure.

## REQ-V855-SUMMLONG-B-3: Label-free features
Compute HalluField temperature statistics, TECP entropy ingredients, top-five rank gaps, and SHIFT-JEV margin ingredients.
Compute entropy and energy decoupling diagnostics from float32 logits with float64 arithmetic.
Cite papers 2509.10753, 2509.00461, 2612.12950, 2610.34329, and 2605.18909.
State proxy limits. Claim no calibration, physical energy measurement, or regulatory coupling.
Keep token features and exact UTF-8 byte spans in hashed sidecars.

### SCENARIO-V855-SUMMLONG-B-3
Compare features with direct calculations. Check entropy invariance and energy shift under constant logit offsets.

## REQ-V855-SUMMLONG-B-4: Atomic retention and replay
Keep raw float32 pairs only for global indices 300,310,...,590.
Set CARNOT_LOGITS_RETENTION to hash_only for all other items.
Commit full items atomically. Check hashes and identities before resume.
Keep the primary JSON below 10 MB. Use nested shard_spec bounds only.

### SCENARIO-V855-SUMMLONG-B-4
Replay checkpoints and 30 raw pairs. Reject changed evidence. Resume without repeating completed items.

## REQ-V855-SUMMLONG-B-5: Owned gates
Use gate_policy current_milestone_only_v1. Gate owned files and direct AST test consumers.
Require strict typing, lint, spec checks, cold replay, strict row lint, and 100 percent owned statement coverage.
Use one verifier predicate. Accept clean and info-only results. Reject warnings and critical flags.
Test completed and blocked payloads with the real adversarial verifier.
Reject missing duration_s in a synthetic completed payload.

### SCENARIO-V855-SUMMLONG-B-5
Test all four severity branches. Accept info flags with exit one. Check both substrate classes.

## REQ-V855-SUMMLONG-B-6: Honest evidence and progress
Publish exact identities, integer seed 10162, SHA256 checksum, positive finite duration, clocks, and initialized phase timings.
Publish readiness, rows, per_unit_rows, gate receipts, and bounded health evidence.
Use blocked for external preconditions. Keep health results outside readiness.
Flush timestamped phase and native call boundaries. Send heartbeats within 60 seconds.
Stop measurement by 3300 seconds. Bound the post-gate repository health run to 120 seconds.
Leave ops and traceability updates to the conductor.

### SCENARIO-V855-SUMMLONG-B-6
Test runner, worker, replay, receipt, and blocked paths. Record health failures and timeouts without gating.
