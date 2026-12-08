# V840 MMLU-Pro Shard C logits (Exp9956)

## Requirements

- REQ-REPORT-9956-AUTH: Authenticate retained Exp9774 runtime, Exp9940 public roster and diagnostic Exp9944 (sha256:cb8fe45c1c7b948e81c12b629c2241b4496e0a18b68385d7cfb0685dc538f0a7). Select only public items 600:900. Reject direct and symlinked label paths before hashing or reading. Label access count stays zero.
- REQ-REPORT-9956-COLLECT: Acquire an exclusive GPU1 GpuLease and retain Exp9774's exact environment and native library/model hashes. Use flash attention, float32 compute, disabled graphs, n_ctx=512, n_batch=512, logits_all=True, memory_clear and L_pad=512. Record the n_ctx override from retained 2048. Run 600 collection forwards and separately count two deterministic spot-check forwards. Generate zero tokens. End measurement within 3300 seconds of runner entry.
- REQ-REPORT-9956-FEATURES: Archive existing float64 answer-token energy, free-energy, top1/top2 margin, spilled-energy and conditional/unconditional entropy traces from T+1 same-pass logits. These are logit diagnostics associated with arXiv:2508.14496 and 2602.18671; they do not claim sampled semantic clustering. Do not add trace-only forwards.
- REQ-REPORT-9956-PARITY: Authenticate diagnostic Exp9944 feature and token-trace sidecars. Compare every Shard C identity, token, feature and trace; require finite maximum absolute numeric difference <=1e-12. Diagnostic history supplies comparison data only, never current execution evidence or gate decisions. Replay recomputes this comparison.
- REQ-REPORT-9956-ARCHIVE: Save 30 raw float32 conditional/unconditional pairs at indices 600,610,...,890, all 300 feature and token-trace rows and hashed receipts. Require bit-exact repeated logits, spot_check_max_abs_logit_error=0.0. Outside-checkout CPU replay authenticates sources and recomputes archived features without labels or model loading.
- REQ-REPORT-9956-OPS: Emit task-linked GPU telemetry, monitor availability, concurrent_model_count=1 and runner_selection=single_gpu_leased_gpu1. Start the clock strictly at runner entry; append disjoint monotonic closed spans without rewriting earlier spans or using filesystem timestamps. Flush every phase boundary and minute-scale call, every 25 items and a heartbeat within 60 seconds. Preserve partial failure evidence and release the lease.
- REQ-REPORT-9956-GATES: Only checks of owned code and every importing test affect readiness. Require owned pytest, 100.0 percent statement coverage with zero exclusions, AST importer check, ruff check, format check, strict mypy, spec coverage, cold replay, adversarial verifier and strict verdict-row lint. Missing checks fail closed. Unified verifier passes iff not timed_out, exit_code in (0,1), reports nonempty, every report loaded with integer max_severity<=0 and every flag severity info. Accept clean severity -1/exit 0 and info-only severity 0/exit 1; reject warnings, critical reports, crashes, malformed reports and timeouts. Timing is measurement only.
- REQ-REPORT-9956-PUBLISH: Before canonical publication, owned tests assert milestone 2026.12.840, task_id exp9956-mmlupro-logits-c and integer experiment_id 9956. Publish all required schema fields, gate_policy=current_milestone_only_v1 and a reproducibility checksum. Readiness means collection integrity. Run `.venv/bin/pytest tests/python -q` once after gates with a safety timeout; health_run records ran/passed/failed/timeouts/wall_time_s and affects_gate=false. Conductor owns ops/status/changelog/traceability reconciliation.

## Scenarios

- SCENARIO-REPORT-9956-AUTH: Hash drift, labels, roster identity/alignment drift and changed literal answer tokens fail closed.
- SCENARIO-REPORT-9956-COLLECT: Mock the complete 300-item path and assert 600 collection plus two validation forwards, 30 pairs and exact repeat agreement.
- SCENARIO-REPORT-9956-FEATURES: Independently compute free energy, margins, spill and entropy from small known logits.
- SCENARIO-REPORT-9956-PARITY: Exact and <=1e-12 diagnostic comparisons pass; numeric, shape, identity, trace and nonfinite drift fail.
- SCENARIO-REPORT-9956-FAILURE: Environment, GPU, load, native call, model identity and deadline failures preserve evidence and close leases.
- SCENARIO-REPORT-9956-ARCHIVE: Raw/sidecar/source/code/phase/hash tampering and rehashed semantic drift fail cold replay.
- SCENARIO-REPORT-9956-GATES: Clean and info-only verifier reports pass; warning, critical, empty, unloaded, unknown flag, malformed, crash and timeout cases fail closed.
- SCENARIO-REPORT-9956-PUBLISH: Gates precede publication; health failures cannot affect readiness; canonical identity is exact.

## Verification

Run owned tests with Coverage.py configuration disabled and zero exclusions, AST importing tests, lint/type/spec checks, the live GPU1 runner, outside-checkout cold replay, unified adversarial verification and strict row lint. Run the bounded repository suite afterward. Preserve V838/V839 source, tests and artifacts unchanged.
