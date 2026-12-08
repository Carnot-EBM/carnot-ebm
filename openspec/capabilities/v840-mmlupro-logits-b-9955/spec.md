# V840 MMLU-Pro Shard B collection (Exp9955)

## Requirements

- REQ-MMLUPRO-9955-1: Authenticate Exp9774 runtime, Exp9940 public roster and
  frozen Q4_K_M model hashes. Select public rows 300:600 only; reject label paths
  before opening or hashing, including symlinks. Never access evaluator labels.
- REQ-MMLUPRO-9955-2: Acquire an exclusive GPU1 GpuLease. Preserve the retained
  CUDA environment, flash attention, FP32 cuBLAS, disabled graphs, n_batch=512,
  logits_all=True and explicit n_ctx=512. Generate zero tokens.
- REQ-MMLUPRO-9955-3: Collect 300 conditional/unconditional pairs (600 collection
  forwards), plus two separately counted deterministic spot re-forwards. Retain
  thirty float32 raw pairs and require bit-exact spot error 0.0.
- REQ-MMLUPRO-9955-4: Archive per-answer-token free energy, top1/top2 margin,
  Semantic Energy (2508.14496), Spilled Energy (2602.18671), entropy and NLL.
  Compare all feature and trace values against hash-pinned diagnostic Exp9943;
  maximum absolute difference must be finite and <=1e-12. Reject structural drift.
- REQ-MMLUPRO-9955-5: Use runner-entry monotonic time, append-only disjoint phase
  spans, task-linked telemetry, concurrent_model_count=1 and flushed progress.
  Release the lease and retain partial evidence on collection failure.
- REQ-MMLUPRO-9955-6: Gates cover only owned code and existing importing tests:
  AST importers, pytest, 100.0% statements with zero exclusions, ruff, formatting,
  strict mypy, spec references, outside-checkout CPU replay, adversarial verification
  and strict verdict-row lint. Unified verifier accepts exit 0 or 1 only, no timeout,
  nonempty loaded reports with max_severity<=0 and exclusively info flags; clean
  severity -1 and info-only severity 0 pass, warning/critical/crash/timeout fail.
- REQ-MMLUPRO-9955-7: Publish experiment_id=9955 (integer), task_id=
  exp9955-mmlupro-logits-b and milestone=2026.12.840. Readiness includes all owned
  checks and collection integrity. Run the repository health suite once after gates
  under a safety timeout, recording every failure/timeout with affects_gate=false.
  Every scored artifact declares gate_policy=current_milestone_only_v1.

## Scenarios

- SCENARIO-MMLUPRO-9955-1: Public identity/hash/span drift fails before inference.
- SCENARIO-MMLUPRO-9955-2: Complete collection archives sixty arrays, 300 traces,
  600 collection forwards and two validation forwards, with zero label reads.
- SCENARIO-MMLUPRO-9955-3: Rehashed feature, trace or diagnostic drift fails replay.
- SCENARIO-MMLUPRO-9955-4: Clean and info-only verifier reports pass; warning,
  critical, malformed, unloaded, empty, crash and timeout reports fail closed.
- SCENARIO-MMLUPRO-9955-5: An unrelated historical health failure never changes
  the positive collection score. Canonical publication follows all owned gates.

## Verification

Owned tests: tests/python/test_v840_mmlupro_logits_b_9955.py. The live runner
executes all owned commands, cold replay and post-gate repository health checks.
Ops/status/traceability reconciliation is delegated to the conductor by the user.
