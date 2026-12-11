# V850 RAGTruth Summary Shard B logits

Use sealed public prompts. Keep the evaluator vault closed.

## REQ-V850-SUMM-SHARD-B-1: Authenticate public inputs

Require pinned Exp10090 evidence and the public projection for rows 170:340.
Copy only PUBLIC_FIELDS. Do not inspect annotation values.
Require pinned Exp10078 C2 settings and frozen model bytes.
Keep start, end, item_count, planned_forwards, and raw_npy_pair_count inside shard_spec.

### SCENARIO-V850-SUMM-SHARD-B-1

Accept the public projection. Reject changed hashes, tokens, roles, order, runtime settings, and model bytes.
Reject evaluator paths before file access.

## REQ-V850-SUMM-SHARD-B-2: Collect with one leased GPU1 model

Use CUDA_VISIBLE_DEVICES=1, L_pad=1024, n_batch=512, n_ubatch=512, n_ctx=2048, and flash_attn=True.
Clear recurrent memory before each pass. Run 340 collection forwards and two fresh repeat forwards.
Generate zero tokens. Access zero labels. Keep evaluator_vault_opened=false.
Stamp every telemetry row with milestone 2026.12.850 and the exact task and experiment identities.

### SCENARIO-V850-SUMM-SHARD-B-2

A complete run has 342 forwards and one model load. Failure closes the model and releases its lease.

## REQ-V850-SUMM-SHARD-B-3: Retain token traces and raw logits

Keep token IDs and half-open UTF-8 answer byte spans. Preserve split character bytes.
Keep conditional and unconditional log probabilities, entropies, and top-two logit margins.
Keep input-side predictability and local contrastive energy. Mark predictability as a causal proxy.
Do not claim trained Yamada-Arase alignment or critical-token attribution.
Store full float32 dual-pass logits for every tenth item. Retain 17 pairs.
Use SHA256 sidecars. Keep primary JSON strictly below 10 MB.

### SCENARIO-V850-SUMM-SHARD-B-3

Verify literal prompt tokenization and each trace length. Rebuild features from authenticated raw arrays.

## REQ-V850-SUMM-SHARD-B-4: Verify exact repeat and atomic resume

Commit complete items atomically. Bind each checkpoint to its inputs and position.
Require spot_check_max_abs_logit_error=0.0 and atomic_resume_max_abs_diff=0.0.

### SCENARIO-V850-SUMM-SHARD-B-4

Resume interrupted runs with the same reader. Reject gaps, corrupt records, changed identities, and repeat drift.

## REQ-V850-SUMM-SHARD-B-5: Gate owned code

Use gate_policy=current_milestone_only_v1. Inspect AST importers and run every direct consumer test.
Require owned pytest, 100.0 percent statements, zero exclusions, ruff, format, strict mypy, and spec coverage.
Require outside-checkout CPU replay, adversarial verification, and strict verdict row consistency.
Fail readiness when a required check fails or is absent.

### SCENARIO-V850-SUMM-SHARD-B-5

Assert exact identities, integer seed 10095, SHA256 checksum, telemetry identities, and primary size.
Test clean, info, warning, and critical verifier branches.
Require zero adversarial flags for completed schemas at 0:170, 170:340, and 340:510.
Require zero flags and zero substrate mismatches for blocked_no_run.

## REQ-V850-SUMM-SHARD-B-6: Bound work and publish evidence

Flush timestamps at phase boundaries and around long calls. Report each 15 items and heartbeat within 60 seconds.
Stop measurement by 3300 seconds. Bound the runner to 4800 seconds.
Initialize phase timings at runner entry. Record clocks, process identity, rows, sidecars, and validation receipts.
Run the full Python suite once after gates. Cap this health run at 300 seconds.
Record all health failures and timeouts. Health never changes gates, verdicts, or readiness.

### SCENARIO-V850-SUMM-SHARD-B-6

CPU replay loads no model. Missing upstream inputs produce blocked evidence.
Report timing as measurements. Leave ops and traceability reconciliation to the conductor.
