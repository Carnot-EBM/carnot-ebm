# V842 ACL Shard A logit archive (Exp9983)

## Requirements

- **REQ-ACL-9983-1**: Authenticate the pinned Exp9980 authority, its public roster SHA256, Exp9981 receipt, canonical pad1024 configuration, model and native libraries before model loading. Read only public rows 0:280; reject evaluator/label paths and malformed public projections.
- **REQ-ACL-9983-2**: Hold an exclusive GPU1 GpuLease with CUDA_VISIBLE_DEVICES=1, use the unchanged qualified pad1024 forward routine, load one frozen Q4_K_M Qwen3.8-27B model, run exactly 560 teacher-forced forwards for 280 items, and generate zero tokens with zero label accesses. Release model and lease on failure; retain checkpoints. Enforce a measurement safety deadline of 3300 seconds from runner entry.
- **REQ-ACL-9983-3**: Compute all traces from the same dual-pass T+1 logit rows. Keep UTF-8 half-open byte offsets even across split Unicode characters. Archive conditional/unconditional token energy, vocabulary free energy, top1/top2 margins, spilled energy, entropy, log-probability grounding gain, evidence-conditioned predictability, and top-k token identities/probabilities/margins and cross-branch stability. These are logit-only diagnostic ingredients, not trained Yamada/Arase evidence alignment, full semantic clustering, trained GURI, or ground-truth CONCOR candidate-pair scores. No labels or extra inference may be used.
- **REQ-ACL-9983-4**: Persist each completed item and its trace; archive float32 raw pairs at indices 0,10,...,270. SHA256-bind sidecars. Spot-check archive save/load against the same live arrays with max absolute error exactly zero and no repeated GPU calls. Cold replay authenticates inputs, code, clocks and sidecars, recomputes all 28 archived feature/trace pairs, verifies reductions and rejects tampering.
- **REQ-ACL-9983-5**: Emit exact identity experiment_id=9983, task_id=exp9983-acl-logits-a, milestone=2026.12.842, target_model provenance, gate_policy=current_milestone_only_v1, closed verdict class, honest verdict, all required counts/references, rows/per_unit_rows, current invocation evidence, task-linked GPU telemetry, runner identity, UTC/monotonic timestamps and append-only disjoint runner-entry phase spans. Flush phase/native-call boundaries and heartbeat at most 45 seconds apart. Timings are measurements only.
- **REQ-ACL-9983-6**: Gate only owned code and AST-discovered importing tests: 100% owned statement coverage with zero exclusions, pytest, ruff, format, strict mypy with direct defining-module imports, spec coverage, cold replay, adversarial verifier and row lint. Unified verifier accepts only loaded, non-timeout reports with severity <=0, zero warning/critical counts, info-only flags, exit code 0 or 1. Missing checks fail. Run full repository pytest once after gates, bounded to at most 600 seconds, preserving failures/timeouts in health_run without affecting readiness. External upstream blocks yield blocked, never partial.

## Scenarios

- **SCENARIO-ACL-9983-1**: Mutating a pin, public row, token alignment, archived array, trace, clock or reduction fails closed before a positive claim.
- **SCENARIO-ACL-9983-2**: A scripted model exercises collection, checkpoints, raw roundtrips, lease cleanup and failure retention; a live invocation separately supplies native GPU evidence.
- **SCENARIO-ACL-9983-3**: Clean (-1) and info-only (0) verifier reports pass; warning (1), critical (2), explicit nonzero counts, malformed reports, timeout and crash fail.

## Verification

Owned pytest with coverage, AST consumers, ruff check/format, strict mypy, spec coverage, outside-checkout cold replay, adversarial_verify.py and strict verdict row lint precede bounded repository health. No historical implementation or ops/status/traceability files are edited; the conductor reconciles those documents.
