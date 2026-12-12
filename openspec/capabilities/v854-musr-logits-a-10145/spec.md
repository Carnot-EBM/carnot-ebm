# V854 MuSR logit collection

## REQ-V854-MUSR-LOGITS-1: Public input authority
Use the pinned Exp10141 public roster and the qualified Exp10078 C2 runtime.
Require 300 unique items, TRAIN120/CAL90/TEST90, and one shard from 0 to 300.
Reject private fields and evaluator paths before file access. Never open the evaluator vault.

### SCENARIO-V854-MUSR-LOGITS-1
Accept the sealed roster. Reject changed hashes, roles, token spans, runtime settings, and private fields.

## REQ-V854-MUSR-LOGITS-2: Live collection
Acquire one exclusive GPU1 lease. Clear model memory before every padded C2 forward.
Run 600 teacher-forced shard forwards and two exact spot checks. Generate zero tokens.
Stamp each telemetry row with milestone 2026.12.854 and the exact task identity.

### SCENARIO-V854-MUSR-LOGITS-2
Complete 602 forwards with exact spot parity. Release the lease after success or failure.

## REQ-V854-MUSR-LOGITS-3: Label-free statistics
Compute HalluField temperature statistics, token entropy statistics, top-five rank gaps, and SHIFT-JEV margin ingredients.
Use float64 arithmetic on float32 logits. State proxy scope and no calibration guarantees.
Keep per-token vectors and UTF-8 byte offsets in authenticated sidecars.

### SCENARIO-V854-MUSR-LOGITS-3
Check entropy, temperature partitions, rank gaps, margins, and consistency against small exact arrays.

## REQ-V854-MUSR-LOGITS-4: Bounded retention and replay
Keep raw float32 pairs only at indices 0,10,...,290. Use hash_only retention for other items.
Commit each full item atomically. Authenticate checkpoints before resume. Require exact checkpoint replay parity.
Keep the primary JSON below 10 MB. Bind all sidecars with SHA256.

### SCENARIO-V854-MUSR-LOGITS-4
Replay all checkpoints and 30 raw pairs. Reject corrupt, changed, reordered, or missing evidence.
Resume interrupted work without repeating completed items.

## REQ-V854-MUSR-LOGITS-5: Current milestone gates
Use gate_policy current_milestone_only_v1. Gate owned code and existing direct AST consumers only.
Require strict typing, lint, spec checks, cold replay, row lint, and 100.0 percent owned statement coverage.
Use one verifier predicate. Clean and info-only reports pass. Warning and critical reports fail.
Test completed model_load_no_generation and blocked_no_run schemas with the real adversarial verifier.

### SCENARIO-V854-MUSR-LOGITS-5
Accept info-only severity zero with flags and exit one. Reject warning, critical, timeout, and bad exits.
Run strict row lint on the final schema. Keep health failures outside readiness and verdicts.

## REQ-V854-MUSR-LOGITS-6: Honest evidence and liveness
Publish exact task, experiment, model, seed, checksum, clocks, timings, readiness, and per-unit rows.
Use blocked for upstream preconditions. Never report partial for external blocks.
Flush timestamped phase boundaries and native call boundaries. Keep heartbeat gaps below 60 seconds.
Stop measurement by 3300 seconds. Run repository health after gates for at most 120 seconds.
Leave ops and traceability reconciliation to the conductor, per the task instruction.

### SCENARIO-V854-MUSR-LOGITS-6
Test the runner, worker, cold replay, subprocess receipts, and blocked publication paths.
Record health failures and timeouts. Never gate on wall-clock measurements.
