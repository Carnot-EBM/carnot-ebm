# V838 NLI FEVER complete native service cost (Exp9936)

## Requirements

- **REQ-COST-9936-1**: Authenticate Exp9774, Exp9933 and Exp9934. Use the
  first 100 sealed pietrolesci/nli_fever TEST300 public items in selection order.
  Never open evaluator label files. Run three fresh sequential exclusive GPU1
  processes under gpu1_fa_fp32_nographs_nb512, with 600 teacher-forced forwards,
  zero generated tokens, explicit task-linked GPU sensors and lease receipts.
- **REQ-COST-9936-2**: Compare paired uncached and content-pinned shared int32
  preparation, alternating order, with fresh-process inference arms A/B/A.
  Require exact tensors and zero cross-process probability drift, native
  decision parity over all 19 Exp9933 heads, and native probability error <=1e-6.
  Authenticate cache bytes; do not substitute sealed predictions for inference.
- **REQ-COST-9936-3**: Measure cold loads, persistent service, CPU feature
  extraction, released TRAIN360 durable adaptation including KAN-CL, HG-CRC,
  CSA and ConfigShift diagnostics. Report cache construction and Amdahl
  projections separately. Timings never determine success. External hardware
  and Rust operation maps contain primary sources and no local speedup claims.
- **REQ-COST-9936-4**: Start the execution clock at runner entry. Append closed,
  disjoint monotonic spans to an fsynced journal; never infer clocks from mtime.
  Enforce measurement/verification/publication safety budgets of 3300/4500/4800s.
  Gate current owned code and all AST-discovered test consumers, with 100 percent
  statement coverage, zero exclusions, pytest, ruff, format, strict mypy, spec
  coverage, outside-checkout replay, adversarial severity zero and strict rows.
  Run bounded full Python repository health only after gates; record all failures
  and timeouts with affects_gate=false under current_milestone_only_v1.
- **REQ-COST-9936-5**: Publish exact integer experiment_id=9936,
  task_id=exp9936-nlifever-complete-cost and milestone=2026.12.838. Bind raw
  measurements, source/code bytes, telemetry and reductions by hashes. Replay
  recomputes heads and aggregates and rejects even rehashed altered evidence.

## Scenarios

- **SCENARIO-COST-9936-1**: Missing checks, drift, changed cache tensors, wrong
  identity, missing telemetry, or overlapping phases disqualify readiness.
- **SCENARIO-COST-9936-2**: Slow preparation reuse and failed historical health
  remain measured observations and do not alter an otherwise passing verdict.
- **SCENARIO-COST-9936-3**: Outside-checkout replay accepts authentic evidence
  and rejects changed source bytes or modified aggregate fields.

## Verification

Owned test: tests/python/test_v838_nlifever_complete_cost_9936.py.
Applicable E2E: real CLI outside-checkout replay, adversarial verifier and
strict verdict rows (the artifact replay pattern in ops/e2e-test-plan.md).
Ops/status/traceability reconciliation is reserved for the conductor.
